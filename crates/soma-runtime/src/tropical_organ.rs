// SPDX-License-Identifier: Apache-2.0
//! Engine 1: Tropical Geometry & Max-Plus / Min-Plus Algorithmic Weight-Organ.
//!
//! Replaces smooth `softmax` (`exp()` + float matmul) with exact **Tropical Semiring**
//! operations:
//! - **Tropical Attention** (1-Lipschitz piecewise-linear `max-plus` attention):
//!   Retrieves exact key-value memories with zero `exp()`, zero softmax blurring, and
//!   sharp polyhedral decision boundaries even at 1,024+ keys.
//! - **Tropical Graph / Shortest-Path Organ** (`min-plus` matrix power `A^(k)`):
//!   Computes exact all-pairs shortest paths, SexOS capability-delegation chains, and
//!   Rust module dependency reachability in pure `(min, +)` tensor iterations — zero
//!   multiplications, zero hallucinations, 100% deterministic.

use anyhow::{bail, Result};

const TROP_INF: f32 = 1e30;

/// Tropical Attention head operating over `(max, +)` / `L_inf` tropical projective distance:
/// `score_j = -max_d |q_d - k_{j,d}|` (exact 1-Lipschitz polyhedral kernel, zero `exp()`).
pub struct TropicalAttentionOrgan {
    pub dim: usize,
    pub val_dim: usize,
    /// Row-major keys `[n_keys, dim]`.
    pub keys: Vec<f32>,
    /// Row-major values `[n_keys, val_dim]`.
    pub values: Vec<f32>,
}

impl TropicalAttentionOrgan {
    pub fn new(dim: usize, val_dim: usize) -> Self {
        Self {
            dim,
            val_dim,
            keys: Vec::new(),
            values: Vec::new(),
        }
    }

    pub fn insert(&mut self, key: &[f32], value: &[f32]) -> Result<()> {
        if key.len() != self.dim || value.len() != self.val_dim {
            bail!("TropicalAttentionOrgan dimension mismatch");
        }
        self.keys.extend_from_slice(key);
        self.values.extend_from_slice(value);
        Ok(())
    }

    pub fn len(&self) -> usize {
        if self.dim == 0 {
            0
        } else {
            self.keys.len() / self.dim
        }
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Exact hard Tropical Attention (`argmax_j (-||q - k_j||_inf)`):
    /// Zero `exp()`, zero float multiplications, exact 1-Lipschitz retrieval with no softmax blur.
    pub fn attend_exact(&self, query: &[f32]) -> Result<(usize, &[f32], f32)> {
        if query.len() != self.dim || self.is_empty() {
            bail!("invalid query or empty tropical memory");
        }
        let n = self.len();
        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;

        for j in 0..n {
            let k = &self.keys[j * self.dim..(j + 1) * self.dim];
            // Tropical L_inf distance (pure abs + max, zero multiplications!)
            let mut max_diff = 0.0f32;
            for d in 0..self.dim {
                let diff = (query[d] - k[d]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
            let score = -max_diff;
            if score > best_score {
                best_score = score;
                best_idx = j;
            }
        }
        let val = &self.values[best_idx * self.val_dim..(best_idx + 1) * self.val_dim];
        Ok((best_idx, val, best_score))
    }
}

/// Tropical Min-Plus Matrix Multiply: `(A ⊗ B)_{ij} = min_k (A_{ik} + B_{kj})`.
///
/// Uses ZERO floating-point multiplications — strictly additions and comparisons.
pub fn tropical_min_plus_matmul(a: &[f32], b: &[f32], n: usize) -> Vec<f32> {
    let mut c = vec![TROP_INF; n * n];
    for i in 0..n {
        let a_row = &a[i * n..(i + 1) * n];
        let c_row = &mut c[i * n..(i + 1) * n];
        for k in 0..n {
            let aik = a_row[k];
            if aik >= TROP_INF * 0.5 {
                continue;
            }
            let b_row = &b[k * n..(k + 1) * n];
            for j in 0..n {
                let cand = aik + b_row[j];
                if cand < c_row[j] {
                    c_row[j] = cand;
                }
            }
        }
    }
    c
}

/// Looped Tropical Graph Solver: computes exact all-pairs shortest paths (e.g., SexOS
/// capability delegation cost / Rust crate dependency depth) in `ceil(log2(n))` repeated
/// tropical squarings `D ← D ⊗ D` (zero multiplies, 100% exact).
pub fn tropical_all_pairs_shortest_paths(adj: &[f32], n: usize) -> Vec<f32> {
    let mut d = adj.to_vec();
    for i in 0..n {
        d[i * n + i] = 0.0;
    }
    let mut step = 1usize;
    while step < n {
        d = tropical_min_plus_matmul(&d, &d, n);
        step *= 2;
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn zero_dim_organ_is_empty_and_errors_instead_of_panicking() {
        let mut org = TropicalAttentionOrgan::new(0, 4);
        assert_eq!(org.len(), 0);
        assert!(org.is_empty());
        assert!(org.attend_exact(&[]).is_err());
        assert!(org.insert(&[], &[0.0; 4]).is_ok());
        assert_eq!(org.len(), 0);
    }

    #[test]
    fn test_tropical_attention_exact_retrieval_1024_keys_zero_blur() {
        let dim = 16;
        let val_dim = 4;
        let mut org = TropicalAttentionOrgan::new(dim, val_dim);
        let mut s: u64 = 0x5452_4F50_4943_0001;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / 16_777_216.0 - 0.5
        };

        let mut all_keys = Vec::new();
        for i in 0..1024 {
            let k: Vec<f32> = (0..dim).map(|_| next() * 2.0).collect();
            let v = vec![i as f32, (i * 2) as f32, (i % 7) as f32, 1.0];
            org.insert(&k, &v).unwrap();
            all_keys.push(k);
        }

        // Probe with tiny L_inf perturbation -> must retrieve 100.0% exact keys with zero blur
        let t0 = Instant::now();
        for (i, k) in all_keys.iter().enumerate() {
            let mut q = k.clone();
            q[0] += 1e-4;
            let (idx, val, score) = org.attend_exact(&q).unwrap();
            assert_eq!(idx, i);
            assert_eq!(val[0], i as f32);
            assert!(score >= -2e-4);
        }
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / 1024.0;
        println!("[BENCH] TropicalAttentionOrgan (1024 keys, dim=16, 0 mul, 0 exp): {avg_us:.2} us/query (100% exact)");
    }

    #[test]
    fn test_tropical_min_plus_shortest_paths_exact_vs_floyd_warshall() {
        let n = 32usize;
        let mut adj = vec![TROP_INF; n * n];
        for i in 0..n {
            adj[i * n + i] = 0.0;
        }
        // Directed SexOS capability/dependency graph with shortcuts
        for i in 0..n {
            adj[i * n + ((i + 1) % n)] = 1.0;
            adj[i * n + ((i + 5) % n)] = 2.5;
            adj[i * n + ((i + 13) % n)] = 4.0;
        }

        let t0 = Instant::now();
        let trop = tropical_all_pairs_shortest_paths(&adj, n);
        let trop_us = t0.elapsed().as_secs_f64() * 1e6;

        // Reference Floyd-Warshall
        let mut fw = adj.clone();
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    let cand = fw[i * n + k] + fw[k * n + j];
                    if cand < fw[i * n + j] {
                        fw[i * n + j] = cand;
                    }
                }
            }
        }
        assert_eq!(trop, fw, "Tropical looped min-plus matmul must be 100% exact vs Floyd-Warshall");
        println!("[BENCH] Tropical Min-Plus Graph Solver (N={n}, 0 multiplies): {trop_us:.1} us (100% exact)");
    }
}

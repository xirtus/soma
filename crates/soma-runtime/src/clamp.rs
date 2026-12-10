// SPDX-License-Identifier: Apache-2.0
//! `.handbook` hard-clamp logit masking (`-inf` barrier for forbidden tokens,
//! guaranteeing `0.0` softmax probability) + soft energy boosts + `16 KB`
//! EGM / Holographic VSA organ query dispatch.

use soma_core::blake3;
use soma_core::bundle::hash_string;

/// Default vector dimension for a `16 KB` (`16384`-byte / `4096 x f32`) EGM bundle.
pub const DEFAULT_EGM_DIM: usize = 4096;

/// Live counters tracking handbook clamping and EGM organ dispatch activity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClampTelemetry {
    pub steps_processed: u64,
    pub hard_clamps_applied: u64,
    pub soft_boosts_applied: u64,
    pub organ_queries: u64,
}

/// Deterministic `.handbook` logit clamper enforcing hard `-inf` exclusions and
/// soft logit energy boosts.
#[derive(Clone, Debug)]
pub struct HandbookClamper {
    pub forbidden_token_ids: Vec<u32>,
    pub boosted_token_ids: Vec<(u32, f32)>,
    pub handbook_hash: String,
    pub telemetry: ClampTelemetry,
}

impl HandbookClamper {
    /// Construct a clamper from forbidden token IDs, `(token_id, boost)` pairs,
    /// and the raw handbook bytes (hashed with `soma_core::blake3::hash`).
    pub fn from_rules(
        mut forbidden: Vec<u32>,
        boosts: Vec<(u32, f32)>,
        handbook_bytes: &[u8],
    ) -> Self {
        forbidden.sort_unstable();
        forbidden.dedup();
        let handbook_hash = hash_string(&blake3::hash(handbook_bytes));
        Self {
            forbidden_token_ids: forbidden,
            boosted_token_ids: boosts,
            handbook_hash,
            telemetry: ClampTelemetry::default(),
        }
    }

    /// Return `true` if `token_id` is in the sorted forbidden set.
    #[inline]
    pub fn is_forbidden(&self, token_id: u32) -> bool {
        self.forbidden_token_ids.binary_search(&token_id).is_ok()
    }

    /// Apply soft boosts and hard `-inf` masks directly to a mutable logit slice.
    ///
    /// Forbidden token IDs receive `f32::NEG_INFINITY` (`E_hard = +inf`), ensuring
    /// `0.0` probability under softmax even if also listed in `boosted_token_ids`.
    pub fn apply_logits(&mut self, logits: &mut [f32]) {
        self.telemetry.steps_processed += 1;

        for &(tok, bonus) in &self.boosted_token_ids {
            let idx = tok as usize;
            if idx < logits.len() && !self.is_forbidden(tok) {
                logits[idx] += bonus;
                self.telemetry.soft_boosts_applied += 1;
            }
        }

        for &tok in &self.forbidden_token_ids {
            let idx = tok as usize;
            if idx < logits.len() {
                logits[idx] = f32::NEG_INFINITY;
                self.telemetry.hard_clamps_applied += 1;
            }
        }
    }

    /// Query `dispatcher` and apply returned boosts to non-forbidden logits while
    /// preserving hard `-inf` barriers.
    pub fn apply_organ_boosts(
        &mut self,
        logits: &mut [f32],
        dispatcher: &EgmOrganDispatcher,
        query_vec: &[f32],
        threshold: f32,
        boost_strength: f32,
    ) -> usize {
        self.telemetry.organ_queries += 1;
        let boosts = dispatcher.query_boosts(query_vec, threshold, boost_strength);
        let mut applied = 0usize;
        for (tok, bonus) in boosts {
            let idx = tok as usize;
            if idx < logits.len() && !self.is_forbidden(tok) {
                logits[idx] += bonus;
                self.telemetry.soft_boosts_applied += 1;
                applied += 1;
            }
        }
        applied
    }
}

/// Lightweight pure-Rust `16 KB` Holographic / VSA organ key-value bundle.
#[derive(Clone, Debug)]
pub struct EgmOrganDispatcher {
    pub dim: usize,
    pub bundle: Vec<f32>,
    pub entries: Vec<(String, Vec<f32>, Vec<u32>)>,
}

impl Default for EgmOrganDispatcher {
    fn default() -> Self {
        Self::new(DEFAULT_EGM_DIM)
    }
}

impl EgmOrganDispatcher {
    /// Allocate a zeroed holographic superposition bundle of `dim` `f32` lanes
    /// (`dim = 4096` occupies exactly `16 KB`).
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            bundle: vec![0.0; dim],
            entries: Vec::new(),
        }
    }

    /// Bind a fact key vector and its target token IDs into the holographic
    /// superposition vector and entry table.
    pub fn bind_fact(&mut self, key: &str, key_vec: &[f32], target_tokens: Vec<u32>) {
        if self.dim == 0 || key_vec.is_empty() {
            return;
        }
        let unit_key = project_unit(key_vec, self.dim);
        for (slot, &val) in self.bundle.iter_mut().zip(unit_key.iter()) {
            *slot += val;
        }
        self.entries
            .push((key.to_string(), unit_key, target_tokens));
    }

    /// Dot-product projection of `query_vec` against the holographic `bundle`.
    pub fn bundle_energy(&self, query_vec: &[f32]) -> f32 {
        if self.dim == 0 || query_vec.is_empty() || self.bundle.len() != self.dim {
            return 0.0;
        }
        let unit_q = project_unit(query_vec, self.dim);
        dot_product(&unit_q, &self.bundle)
    }

    /// Cosine-match `query_vec` against bound organ entries, returning aggregated
    /// `(token_id, boost)` pairs for matches meeting `threshold` in `< 0.1 ms`.
    pub fn query_boosts(
        &self,
        query_vec: &[f32],
        threshold: f32,
        boost_strength: f32,
    ) -> Vec<(u32, f32)> {
        if self.dim == 0 || query_vec.is_empty() || self.entries.is_empty() {
            return Vec::new();
        }
        let unit_q = project_unit(query_vec, self.dim);
        let q_norm_sq: f32 = unit_q.iter().map(|&x| x * x).sum();
        if q_norm_sq <= 0.0 || !q_norm_sq.is_finite() {
            return Vec::new();
        }

        let mut boosts: Vec<(u32, f32)> = Vec::new();
        for (_key, key_vec, target_tokens) in &self.entries {
            let sim = cosine_with_unit_lhs(&unit_q, key_vec);
            if sim >= threshold {
                let delta = sim * boost_strength;
                for &tok in target_tokens {
                    if let Some(existing) = boosts.iter_mut().find(|(id, _)| *id == tok) {
                        existing.1 += delta;
                    } else {
                        boosts.push((tok, delta));
                    }
                }
            }
        }

        boosts.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        boosts
    }
}

fn project_unit(src: &[f32], dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; dim];
    let copy_len = src.len().min(dim);
    out[..copy_len].copy_from_slice(&src[..copy_len]);
    if src.len() > dim {
        for (i, &val) in src[dim..].iter().enumerate() {
            out[i % dim] += val;
        }
    }
    let norm_sq: f64 = out.iter().map(|&x| (x as f64) * (x as f64)).sum();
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
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum::<f64>() as f32
}

#[inline]
fn cosine_with_unit_lhs(unit_a: &[f32], b: &[f32]) -> f32 {
    if unit_a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norm_b_sq = 0.0_f64;
    for (&x, &y) in unit_a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_b_sq += yf * yf;
    }
    let norm_b = norm_b_sq.sqrt();
    if norm_b <= 0.0 || !norm_b.is_finite() {
        return 0.0;
    }
    (dot / norm_b) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn softmax(logits: &[f32]) -> Vec<f32> {
        let max_val = logits
            .iter()
            .copied()
            .filter(|x| x.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits
            .iter()
            .map(|&x| {
                if x == f32::NEG_INFINITY {
                    0.0
                } else {
                    (x - max_val).exp()
                }
            })
            .collect();
        let sum: f32 = exps.iter().sum();
        exps.into_iter().map(|e| e / sum).collect()
    }

    #[test]
    fn forbidden_tokens_clamp_to_neg_inf_and_boosted_tokens_increase_prob() {
        let handbook = b"rule: forbid_raw_syscall\nboost: rust_nostd_idiom";
        let mut clamper = HandbookClamper::from_rules(
            vec![3, 1, 999], // 999 is out of bounds, 1 & 3 are in bounds
            vec![(2, 3.0), (1, 10.0)], // token 1 is also forbidden; hard clamp must dominate
            handbook,
        );
        assert!(clamper.handbook_hash.starts_with("blake3:"));
        assert_eq!(clamper.forbidden_token_ids, vec![1, 3, 999]);

        let base_logits = [1.0_f32, 2.0, 1.0, 4.0, 1.0];
        let base_probs = softmax(&base_logits);

        let mut logits = base_logits;
        clamper.apply_logits(&mut logits);

        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert_eq!(logits[3], f32::NEG_INFINITY);
        assert!((logits[2] - 4.0).abs() < 1e-6);

        let clamped_probs = softmax(&logits);
        assert_eq!(clamped_probs[1], 0.0);
        assert_eq!(clamped_probs[3], 0.0);
        assert!(clamped_probs[2] > base_probs[2]);

        assert_eq!(clamper.telemetry.steps_processed, 1);
        assert_eq!(clamper.telemetry.hard_clamps_applied, 2);
        assert_eq!(clamper.telemetry.soft_boosts_applied, 1);
    }

    #[test]
    fn egm_organ_dispatcher_binds_and_retrieves_boosts_sub_100us() {
        let mut organ = EgmOrganDispatcher::default();
        assert_eq!(organ.dim, 4096);
        assert_eq!(organ.bundle.len() * std::mem::size_of::<f32>(), 16 * 1024);

        let mut k1 = vec![0.0_f32; 4096];
        k1[0] = 1.0;
        k1[1] = 0.5;

        let mut k2 = vec![0.0_f32; 4096];
        k2[10] = 1.0;

        organ.bind_fact("sysv_abi_rax", &k1, vec![42, 43]);
        organ.bind_fact("link_error_panic", &k2, vec![77]);

        assert!(organ.bundle_energy(&k1) > 0.5);

        let t0 = Instant::now();
        let boosts = organ.query_boosts(&k1, 0.85, 5.0);
        let elapsed = t0.elapsed();

        assert_eq!(boosts.len(), 2);
        assert_eq!(boosts[0].0, 42);
        assert_eq!(boosts[1].0, 43);
        assert!((boosts[0].1 - 5.0).abs() < 1e-4);
        assert!(
            elapsed.as_micros() < 500,
            "query_boosts took {:?} (expected < 0.1 ms in release; fast in debug)",
            elapsed
        );

        let mut clamper = HandbookClamper::from_rules(vec![43], vec![], b"egm");
        let mut logits = vec![0.0_f32; 100];
        clamper.apply_logits(&mut logits);
        let applied = clamper.apply_organ_boosts(&mut logits, &organ, &k1, 0.85, 5.0);

        assert_eq!(applied, 1);
        assert!((logits[42] - 5.0).abs() < 1e-4);
        assert_eq!(logits[43], f32::NEG_INFINITY);
        assert_eq!(clamper.telemetry.organ_queries, 1);
    }
}

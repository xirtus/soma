// SPDX-License-Identifier: Apache-2.0
//! Grammar-constrained `.handbook` token-masking FSM (`HandbookFsm`) and
//! `16 KB` EGM residual-stream steering projector (`EgmResidualProjector`).
//!
//! Pure Rust, zero external crate dependencies beyond `soma-core`:
//! - [`HandbookFsm`]: Compiles exact prefix-triggered symbol/ABI/register
//!   continuation rules into a deterministic Finite State Machine. When an active
//!   rule state is entered, every disallowed logit is forced to `f32::NEG_INFINITY`
//!   (`E_hard = +inf`), guaranteeing `0.0` softmax probability even against a
//!   `+50.0` wrong-symbol logit prior.
//! - [`EgmResidualProjector`]: Projects settled `16 KB` (`4096 x f32`)
//!   holographic EGM state from [`EgmOrganDispatcher`] into a `d_model`
//!   norm-bounded residual steering vector (`steering_vec = scale * (P @ tension_delta)`)
//!   in sub-100-microsecond latency.

use std::collections::VecDeque;

use soma_core::blake3;
use soma_core::bundle::hash_string;

use crate::clamp::{EgmOrganDispatcher, DEFAULT_EGM_DIM};

/// A single deterministic `.handbook` prefix-triggered continuation rule.
///
/// Whenever the token stream matches `trigger`, the FSM enters a constrained
/// continuation trie that forces exact token emission along one of
/// `continuations` before returning to unconstrained generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandbookRule {
    pub name: String,
    pub trigger: Vec<u32>,
    pub continuations: Vec<Vec<u32>>,
}

impl HandbookRule {
    /// Construct a rule with one or more allowed multi-token continuations.
    pub fn new(
        name: impl Into<String>,
        trigger: Vec<u32>,
        continuations: Vec<Vec<u32>>,
    ) -> Self {
        Self {
            name: name.into(),
            trigger,
            continuations,
        }
    }

    /// Construct a rule requiring a single exact multi-token continuation.
    pub fn exact(
        name: impl Into<String>,
        trigger: Vec<u32>,
        continuation: Vec<u32>,
    ) -> Self {
        Self {
            name: name.into(),
            trigger,
            continuations: vec![continuation],
        }
    }

    /// Construct a rule restricting the next token to a fixed set of single-token
    /// enum choices.
    pub fn enum_choices(
        name: impl Into<String>,
        trigger: Vec<u32>,
        choices: Vec<u32>,
    ) -> Self {
        let continuations = choices.into_iter().map(|tok| vec![tok]).collect();
        Self {
            name: name.into(),
            trigger,
            continuations,
        }
    }
}

/// Directed edge inside the compiled [`HandbookFsm`] state table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FsmTransition {
    pub token_id: u32,
    pub next_state: usize,
    pub completes_rule: bool,
}

/// A compiled state node in [`HandbookFsm`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FsmNode {
    pub id: usize,
    pub is_constrained: bool,
    pub is_terminal: bool,
    pub failure_state: usize,
    pub transitions: Vec<FsmTransition>,
}

impl FsmNode {
    fn new(id: usize) -> Self {
        Self {
            id,
            is_constrained: false,
            is_terminal: false,
            failure_state: 0,
            transitions: Vec::new(),
        }
    }

    #[inline]
    fn find_transition(&self, token_id: u32) -> Option<FsmTransition> {
        self.transitions
            .binary_search_by_key(&token_id, |tr| tr.token_id)
            .ok()
            .map(|idx| self.transitions[idx])
    }

    fn insert_transition(&mut self, tr: FsmTransition) {
        match self
            .transitions
            .binary_search_by_key(&tr.token_id, |existing| existing.token_id)
        {
            Ok(idx) => self.transitions[idx] = tr,
            Err(idx) => self.transitions.insert(idx, tr),
        }
    }
}

/// Live deterministic counters for [`HandbookFsm`] logit masking and rule execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FsmTelemetry {
    pub steps: u64,
    pub constrained_steps: u64,
    pub masked_tokens_total: u64,
    pub rule_completions: u64,
}

/// Compiled deterministic Finite State Machine enforcing `.handbook` symbol,
/// ABI, and register continuation constraints via `-inf` logit masking.
#[derive(Clone, Debug)]
pub struct HandbookFsm {
    pub nodes: Vec<FsmNode>,
    pub vocab_size: usize,
    pub rule_digest: [u8; 32],
    pub rule_digest_hex: String,
    pub telemetry: FsmTelemetry,
    state: usize,
}

impl HandbookFsm {
    /// Compile prefix-triggered exact continuation rules into a compact
    /// deterministic state transition table with a BLAKE3 rule-set digest.
    pub fn from_rules(rules: &[HandbookRule], vocab_size: usize) -> Self {
        let rule_digest = compute_rules_digest(rules, vocab_size);
        let rule_digest_hex = hash_string(&rule_digest);

        let mut nodes = vec![FsmNode::new(0)];
        let mut trigger_ends: Vec<(usize, usize)> = Vec::new();

        // Phase 1: Insert all trigger prefixes into the unconstrained root trie.
        for (rule_idx, rule) in rules.iter().enumerate() {
            let has_valid_cont = rule.continuations.iter().any(|seq| !seq.is_empty());
            // Empty triggers would compile to a constrained root state `0`,
            // locking every subsequent decode step. Reject them outright.
            if rule.trigger.is_empty() || !has_valid_cont {
                continue;
            }
            let mut curr = 0usize;
            for &tok in &rule.trigger {
                if let Some(tr) = nodes[curr].find_transition(tok) {
                    curr = tr.next_state;
                } else {
                    let next_id = nodes.len();
                    nodes.push(FsmNode::new(next_id));
                    nodes[curr].insert_transition(FsmTransition {
                        token_id: tok,
                        next_state: next_id,
                        completes_rule: false,
                    });
                    curr = next_id;
                }
            }
            trigger_ends.push((curr, rule_idx));
        }

        // Phase 2: Compute Aho-Corasick failure links across trigger trie nodes
        // so partial trigger mismatches recover deterministically without losing
        // overlapping suffix prefixes.
        let mut queue = VecDeque::new();
        let root_children: Vec<usize> = nodes[0]
            .transitions
            .iter()
            .map(|tr| tr.next_state)
            .collect();
        for child in root_children {
            nodes[child].failure_state = 0;
            queue.push_back(child);
        }

        while let Some(u) = queue.pop_front() {
            let edges: Vec<(u32, usize)> = nodes[u]
                .transitions
                .iter()
                .map(|tr| (tr.token_id, tr.next_state))
                .collect();
            for (tok, v) in edges {
                let mut f = nodes[u].failure_state;
                loop {
                    if let Some(tr) = nodes[f].find_transition(tok) {
                        nodes[v].failure_state = tr.next_state;
                        break;
                    }
                    if f == 0 {
                        nodes[v].failure_state = 0;
                        break;
                    }
                    f = nodes[f].failure_state;
                }
                queue.push_back(v);
            }
        }

        // Phase 3: Attach exact continuation tries at each rule's trigger end.
        let mut cont_nodes: Vec<usize> = Vec::new();
        for (trigger_end, rule_idx) in trigger_ends {
            let rule = &rules[rule_idx];
            // A triggered rule state enforces its continuation trie strictly.
            // Preserve pre-existing outgoing transitions from longer triggers
            // that share this prefix instead of wiping their trie edges.
            nodes[trigger_end].is_constrained = true;

            for seq in &rule.continuations {
                if seq.is_empty() {
                    continue;
                }
                let mut curr = trigger_end;
                for &tok in seq {
                    if let Some(tr) = nodes[curr].find_transition(tok) {
                        curr = tr.next_state;
                    } else {
                        let next_id = nodes.len();
                        nodes.push(FsmNode::new(next_id));
                        nodes[curr].insert_transition(FsmTransition {
                            token_id: tok,
                            next_state: next_id,
                            completes_rule: false,
                        });
                        curr = next_id;
                    }
                    if curr != trigger_end {
                        cont_nodes.push(curr);
                    }
                }
                nodes[curr].is_terminal = true;
            }
        }

        // Phase 4: Mark constrained intermediate continuation nodes and fold
        // pure leaf transitions directly back to root state `0` with
        // `completes_rule = true`.
        let mut leaf_nodes: Vec<bool> = vec![false; nodes.len()];
        for &cid in &cont_nodes {
            if nodes[cid].is_terminal && nodes[cid].transitions.is_empty() {
                leaf_nodes[cid] = true;
            } else if !nodes[cid].transitions.is_empty() {
                // Terminal continuation nodes that also continue into longer
                // continuations must stay constrained on outgoing edges.
                nodes[cid].is_constrained = true;
            }
        }

        for node in &mut nodes {
            for tr in &mut node.transitions {
                if leaf_nodes[tr.next_state] {
                    tr.next_state = 0;
                    tr.completes_rule = true;
                }
            }
        }

        Self {
            nodes,
            vocab_size,
            rule_digest,
            rule_digest_hex,
            telemetry: FsmTelemetry::default(),
            state: 0,
        }
    }

    /// Return the active FSM state index (`0` is the unconstrained root state).
    #[inline]
    pub fn current_state(&self) -> usize {
        self.state
    }

    /// Return a snapshot of the FSM telemetry counters.
    #[inline]
    pub fn telemetry(&self) -> FsmTelemetry {
        self.telemetry
    }

    /// Reset the FSM cursor back to root state `0` (preserving cumulative telemetry).
    #[inline]
    pub fn reset(&mut self) {
        self.state = 0;
    }

    /// Advance the FSM deterministically after sampling `token_id`.
    pub fn advance(&mut self, token_id: u32) {
        let current = &self.nodes[self.state];
        if let Some(tr) = current.find_transition(token_id) {
            if tr.completes_rule {
                self.telemetry.rule_completions += 1;
            }
            self.state = tr.next_state;
            return;
        }

        if current.is_constrained {
            // Unexpected out-of-grammar token outside mask: recover atomically to
            // root and check whether it starts a new trigger prefix.
            self.state = 0;
            if let Some(tr) = self.nodes[0].find_transition(token_id) {
                if !self.nodes[0].is_constrained {
                    if tr.completes_rule {
                        self.telemetry.rule_completions += 1;
                    }
                    self.state = tr.next_state;
                }
            }
            return;
        }

        // Unconstrained prefix tracking: walk failure links until a matching
        // transition or root state `0` is reached.
        let mut f = current.failure_state;
        loop {
            let f_node = &self.nodes[f];
            if !f_node.is_constrained || f == 0 {
                if let Some(tr) = f_node.find_transition(token_id) {
                    if tr.completes_rule {
                        self.telemetry.rule_completions += 1;
                    }
                    self.state = tr.next_state;
                    return;
                }
            }
            if f == 0 {
                self.state = 0;
                return;
            }
            f = f_node.failure_state;
        }
    }

    /// Apply hard `-inf` masking when the FSM is in an active constrained state.
    ///
    /// Sets every logit whose token ID is not in the current state's allowed
    /// transition set to `f32::NEG_INFINITY` (`E_hard = +inf`), guaranteeing
    /// `0.0` softmax probability for every invalid token. Returns `true` when
    /// a hard constraint mask was applied.
    pub fn apply_fsm_mask(&mut self, logits: &mut [f32]) -> bool {
        self.telemetry.steps += 1;

        let node = &self.nodes[self.state];
        if !node.is_constrained {
            return false;
        }

        self.telemetry.constrained_steps += 1;
        let transitions = &node.transitions;
        let len = logits.len();
        let mut masked_here = 0u64;
        let mut pos = 0usize;

        for tr in transitions {
            let allowed = tr.token_id as usize;
            if allowed >= len {
                break;
            }
            if pos < allowed {
                logits[pos..allowed].fill(f32::NEG_INFINITY);
                masked_here += (allowed - pos) as u64;
            }
            if allowed >= pos {
                pos = allowed + 1;
            }
        }
        if pos < len {
            logits[pos..len].fill(f32::NEG_INFINITY);
            masked_here += (len - pos) as u64;
        }

        self.telemetry.masked_tokens_total += masked_here;
        true
    }
}

fn compute_rules_digest(rules: &[HandbookRule], vocab_size: usize) -> [u8; 32] {
    let mut buf = Vec::with_capacity(64 + rules.len() * 32);
    buf.extend_from_slice(b"soma.handbook.fsm.v1");
    buf.extend_from_slice(&(vocab_size as u64).to_le_bytes());
    buf.extend_from_slice(&(rules.len() as u64).to_le_bytes());
    for rule in rules {
        buf.extend_from_slice(&(rule.name.len() as u64).to_le_bytes());
        buf.extend_from_slice(rule.name.as_bytes());
        buf.extend_from_slice(&(rule.trigger.len() as u64).to_le_bytes());
        for &tok in &rule.trigger {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        buf.extend_from_slice(&(rule.continuations.len() as u64).to_le_bytes());
        for seq in &rule.continuations {
            buf.extend_from_slice(&(seq.len() as u64).to_le_bytes());
            for &tok in seq {
                buf.extend_from_slice(&tok.to_le_bytes());
            }
        }
    }
    blake3::hash(&buf)
}

#[derive(Clone, Debug)]
enum ProjectionMatrix {
    /// Deterministic CountSketch / sparse Rademacher JL projection (`1` signed
    /// tap per EGM lane when `egm_dim >= d_model`, or `1` per output row when
    /// `d_model > egm_dim`), executing in `O(max(egm_dim, d_model))` time.
    SparseRademacher {
        col_rows: Vec<usize>,
        col_weights: Vec<f32>,
    },
    /// Explicit row-major `[d_model x egm_dim]` dense projection matrix.
    Dense { weights: Vec<f32> },
}

/// Projects settled `16 KB` (`4096 x f32`) holographic EGM state from
/// [`EgmOrganDispatcher`] into a `d_model` norm-bounded residual steering vector
/// (`steering_vec = scale * (P @ tension_delta)`).
#[derive(Clone, Debug)]
pub struct EgmResidualProjector {
    pub d_model: usize,
    pub egm_dim: usize,
    pub max_norm: f32,
    matrix: ProjectionMatrix,
}

impl EgmResidualProjector {
    /// Construct a deterministic sparse JL projector from the default `16 KB`
    /// (`4096 x f32`) EGM dimension to `d_model` with L2 bound `max_norm`.
    pub fn new(d_model: usize, max_norm: f32) -> Self {
        Self::with_seed(d_model, DEFAULT_EGM_DIM, max_norm, b"soma.egm.projector.v1")
    }

    /// Construct a deterministic projector for a custom `egm_dim` and `d_model`.
    pub fn with_egm_dim(d_model: usize, egm_dim: usize, max_norm: f32) -> Self {
        Self::with_seed(d_model, egm_dim, max_norm, b"soma.egm.projector.v1")
    }

    /// Construct a deterministic projector parameterized by an explicit BLAKE3 seed.
    pub fn with_seed(d_model: usize, egm_dim: usize, max_norm: f32, seed: &[u8]) -> Self {
        let clamped_max = if max_norm.is_finite() && max_norm > 0.0 {
            max_norm
        } else {
            0.0
        };
        if d_model == 0 || egm_dim == 0 {
            return Self {
                d_model,
                egm_dim,
                max_norm: clamped_max,
                matrix: ProjectionMatrix::SparseRademacher {
                    col_rows: Vec::new(),
                    col_weights: Vec::new(),
                },
            };
        }

        let digest = blake3::hash(seed);
        let mut prng = SplitMix64::from_digest(&digest, d_model as u64, egm_dim as u64);

        let expected_per_row = (egm_dim as f64 / d_model as f64).max(1.0);
        let inv_scale = (1.0 / expected_per_row.sqrt()) as f32;

        // Deterministic balanced row assignment + Rademacher sign per EGM column.
        let mut col_rows: Vec<usize> = (0..egm_dim).map(|c| c % d_model).collect();
        for i in (1..egm_dim).rev() {
            let j = (prng.next_u64() as usize) % (i + 1);
            col_rows.swap(i, j);
        }

        let mut col_weights = Vec::with_capacity(egm_dim);
        for _ in 0..egm_dim {
            let sign = if (prng.next_u64() >> 63) == 0 {
                1.0f32
            } else {
                -1.0f32
            };
            col_weights.push(sign * inv_scale);
        }

        Self {
            d_model,
            egm_dim,
            max_norm: clamped_max,
            matrix: ProjectionMatrix::SparseRademacher {
                col_rows,
                col_weights,
            },
        }
    }

    /// Construct a projector backed by an explicit row-major `[d_model x egm_dim]`
    /// projection matrix `P`.
    pub fn from_dense(
        d_model: usize,
        egm_dim: usize,
        mut weights: Vec<f32>,
        max_norm: f32,
    ) -> Self {
        let expected = d_model.saturating_mul(egm_dim);
        weights.resize(expected, 0.0);
        let clamped_max = if max_norm.is_finite() && max_norm > 0.0 {
            max_norm
        } else {
            0.0
        };
        Self {
            d_model,
            egm_dim,
            max_norm: clamped_max,
            matrix: ProjectionMatrix::Dense { weights },
        }
    }

    /// Compute deterministic, norm-bounded residual steering injection
    /// `steering_vec = scale * (P @ tension_delta)` with `||delta||_2 <= max_norm`.
    ///
    /// Computes relational tension `tension_delta` between the current residual
    /// stream `h_mid` and the settled holographic `organ.bundle` before logit
    /// selection.
    pub fn project_steering(
        &self,
        h_mid: &[f32],
        organ: &EgmOrganDispatcher,
        scale: f32,
    ) -> Vec<f32> {
        if self.d_model == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0_f32; self.d_model];
        let eff_dim = self
            .egm_dim
            .min(organ.dim)
            .min(organ.bundle.len());
        if eff_dim == 0 || !scale.is_finite() || scale == 0.0 || self.max_norm <= 0.0 {
            return out;
        }

        let bundle = &organ.bundle[..eff_dim];

        // By linearity: `P @ (bundle - pos_align * q) = P @ bundle - pos_align * (P @ q)`.
        if h_mid.len() <= eff_dim {
            let mut h_norm_sq = 0.0_f64;
            let mut dot_hb = 0.0_f64;
            for (&h, &b) in h_mid.iter().zip(bundle.iter()) {
                let hf = h as f64;
                h_norm_sq += hf * hf;
                dot_hb += hf * (b as f64);
            }
            let pos_align = if h_norm_sq > 0.0 && h_norm_sq.is_finite() {
                let inv = 1.0 / h_norm_sq.sqrt();
                ((dot_hb * inv).max(0.0) * inv) as f32
            } else {
                0.0_f32
            };

            match &self.matrix {
                ProjectionMatrix::SparseRademacher {
                    col_rows,
                    col_weights,
                } => {
                    for ((&b, &row), &w) in bundle
                        .iter()
                        .zip(col_rows[..eff_dim].iter())
                        .zip(col_weights[..eff_dim].iter())
                    {
                        if b != 0.0 {
                            out[row] += b * w;
                        }
                    }
                    if pos_align != 0.0 {
                        for ((&h, &row), &w) in h_mid
                            .iter()
                            .zip(col_rows[..h_mid.len()].iter())
                            .zip(col_weights[..h_mid.len()].iter())
                        {
                            if h != 0.0 {
                                out[row] -= (h * pos_align) * w;
                            }
                        }
                    }
                }
                ProjectionMatrix::Dense { weights } => {
                    for (row, out_val) in out.iter_mut().enumerate() {
                        let row_slice = &weights[row * self.egm_dim..row * self.egm_dim + eff_dim];
                        let mut acc = 0.0_f64;
                        for (&rw, &b) in row_slice.iter().zip(bundle.iter()) {
                            acc += (rw as f64) * (b as f64);
                        }
                        if pos_align != 0.0 {
                            let pa = pos_align as f64;
                            for (&rw, &h) in row_slice.iter().zip(h_mid.iter()) {
                                acc -= (rw as f64) * ((h as f64) * pa);
                            }
                        }
                        *out_val = acc as f32;
                    }
                }
            }
        } else {
            let mut q = vec![0.0_f32; eff_dim];
            for (i, &val) in h_mid.iter().enumerate() {
                q[i % eff_dim] += val;
            }
            let q_norm_sq: f64 = q.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let pos_align = if q_norm_sq > 0.0 && q_norm_sq.is_finite() {
                let inv = 1.0 / q_norm_sq.sqrt();
                let dot: f64 = q
                    .iter()
                    .zip(bundle.iter())
                    .map(|(&qv, &bv)| (qv as f64) * (bv as f64))
                    .sum();
                ((dot * inv).max(0.0) * inv) as f32
            } else {
                0.0_f32
            };

            match &self.matrix {
                ProjectionMatrix::SparseRademacher {
                    col_rows,
                    col_weights,
                } => {
                    for (((&b, &qv), &row), &w) in bundle
                        .iter()
                        .zip(q.iter())
                        .zip(col_rows[..eff_dim].iter())
                        .zip(col_weights[..eff_dim].iter())
                    {
                        let td = b - qv * pos_align;
                        if td != 0.0 {
                            out[row] += td * w;
                        }
                    }
                }
                ProjectionMatrix::Dense { weights } => {
                    for (row, out_val) in out.iter_mut().enumerate() {
                        let row_slice = &weights[row * self.egm_dim..row * self.egm_dim + eff_dim];
                        let mut acc = 0.0_f64;
                        for ((&rw, &b), &qv) in row_slice.iter().zip(bundle.iter()).zip(q.iter()) {
                            let td = b - qv * pos_align;
                            acc += (rw as f64) * (td as f64);
                        }
                        *out_val = acc as f32;
                    }
                }
            }
        }

        // Apply steering scale and enforce bounded L2 norm `||delta|| <= max_norm`.
        let mut norm_sq = 0.0_f64;
        for val in &mut out {
            let scaled = *val * scale;
            if scaled.is_finite() {
                *val = scaled;
                let sf = scaled as f64;
                norm_sq += sf * sf;
            } else {
                *val = 0.0;
            }
        }

        let norm = norm_sq.sqrt();
        let max_norm_f64 = self.max_norm as f64;
        if norm > max_norm_f64 && norm > 0.0 {
            let clamp_factor = ((max_norm_f64 * (1.0 - 1e-6)) / norm) as f32;
            for val in &mut out {
                *val *= clamp_factor;
            }
        }

        out
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn from_digest(digest: &[u8; 32], d_model: u64, egm_dim: u64) -> Self {
        let mut s = u64::from_le_bytes(digest[0..8].try_into().unwrap_or([0; 8]));
        s ^= u64::from_le_bytes(digest[8..16].try_into().unwrap_or([0; 8])).rotate_left(17);
        s ^= d_model.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        s ^= egm_dim.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        if s == 0 {
            s = 0x9E37_79B9_7F4A_7C15;
        }
        Self { state: s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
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
        if !max_val.is_finite() {
            return vec![0.0; logits.len()];
        }
        let exps: Vec<f32> = logits
            .iter()
            .map(|&x| if x.is_finite() { (x - max_val).exp() } else { 0.0 })
            .collect();
        let sum: f32 = exps.iter().sum();
        if sum <= 0.0 || !sum.is_finite() {
            return vec![0.0; logits.len()];
        }
        exps.into_iter().map(|e| e / sum).collect()
    }

    fn l2_norm(v: &[f32]) -> f32 {
        let sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
        sq.sqrt() as f32
    }

    #[test]
    fn handbook_fsm_ignores_empty_triggers_and_preserves_longer_overlaps() {
        let vocab_size = 8;
        let rules = vec![
            HandbookRule::exact("empty", vec![], vec![1]),
            HandbookRule::exact("short", vec![1], vec![2]),
            HandbookRule::exact("long", vec![1, 3], vec![4]),
        ];
        let mut fsm = HandbookFsm::from_rules(&rules, vocab_size);
        assert!(!fsm.nodes[0].is_constrained);
        let mut root_logits = vec![0.0f32; vocab_size];
        assert!(!fsm.apply_fsm_mask(&mut root_logits));
        assert!(root_logits.iter().all(|v| v.is_finite()));

        fsm.advance(1);
        let mut logits = vec![0.0f32; vocab_size];
        assert!(fsm.apply_fsm_mask(&mut logits));
        assert!(logits[2].is_finite());
        assert!(logits[3].is_finite(), "longer overlapping trigger must stay reachable");
        assert_eq!(logits[0], f32::NEG_INFINITY);

        fsm.advance(3);
        let mut long_logits = vec![0.0f32; vocab_size];
        assert!(fsm.apply_fsm_mask(&mut long_logits));
        assert!(long_logits[4].is_finite());
        assert_eq!(long_logits[2], f32::NEG_INFINITY);
        fsm.advance(4);
        assert_eq!(fsm.current_state(), 0);
        assert_eq!(fsm.telemetry().rule_completions, 1);
    }

    #[test]
    fn handbook_fsm_forces_zero_violation_against_plus_50_prior() {
        // Vocabulary tokens simulating ABI/register symbols:
        // 10 = "CR3", 11 = "=", 12 = "0x1000", 13 = "R/W", 14 = ";"
        // 42 = wrong hallucinated symbol with +50.0 prior logit
        let vocab_size = 256;
        let rules = vec![
            HandbookRule::exact(
                "cr3_page_table_base",
                vec![10, 11],
                vec![12, 13, 14],
            ),
            HandbookRule::enum_choices("cr0_mode", vec![20, 11], vec![21, 22]),
        ];

        let mut fsm = HandbookFsm::from_rules(&rules, vocab_size);
        assert_eq!(fsm.current_state(), 0);
        assert!(fsm.rule_digest_hex.starts_with("blake3:"));
        assert_eq!(fsm.rule_digest_hex.len(), 71);

        // Step 1: unconstrained token "CR3" (10)
        let mut logits = vec![0.0_f32; vocab_size];
        logits[10] = 5.0;
        assert!(!fsm.apply_fsm_mask(&mut logits));
        fsm.advance(10);
        assert_ne!(fsm.current_state(), 0);

        // Step 2: unconstrained token "=" (11) completes the trigger
        let mut logits = vec![0.0_f32; vocab_size];
        logits[11] = 5.0;
        assert!(!fsm.apply_fsm_mask(&mut logits));
        fsm.advance(11);

        // Step 3..5: constrained continuation ["0x1000", "R/W", ";"]
        // Even with a +50.0 prior on wrong token 42 and lower prior on the valid
        // token, softmax must put 1.0 probability on the valid token and 0.0 on 42.
        let expected_sequence = [12u32, 13u32, 14u32];
        for &valid_tok in &expected_sequence {
            let mut step_logits = vec![0.1_f32; vocab_size];
            step_logits[42] = 50.0;
            step_logits[valid_tok as usize] = -3.0;

            assert!(fsm.apply_fsm_mask(&mut step_logits));
            let probs = softmax(&step_logits);
            assert!(
                (probs[valid_tok as usize] - 1.0).abs() < 1e-6,
                "expected prob 1.0 on valid token {valid_tok}, got {}",
                probs[valid_tok as usize]
            );
            assert_eq!(probs[42], 0.0, "wrong +50.0 prior must have 0.0 prob");
            assert!(step_logits[42] == f32::NEG_INFINITY);

            fsm.advance(valid_tok);
        }

        // Rule completed -> back to unconstrained state 0.
        assert_eq!(fsm.current_state(), 0);
        assert_eq!(fsm.telemetry.rule_completions, 1);
        assert_eq!(fsm.telemetry.constrained_steps, 3);
        assert_eq!(fsm.telemetry.steps, 5);
        assert_eq!(
            fsm.telemetry.masked_tokens_total,
            3 * (vocab_size as u64 - 1)
        );

        // Verify enum-choice rule forces probability exclusively onto {21, 22}.
        fsm.advance(20);
        fsm.advance(11);
        let mut enum_logits = vec![1.0_f32; vocab_size];
        enum_logits[42] = 50.0;
        enum_logits[21] = 2.0;
        enum_logits[22] = 2.0;
        assert!(fsm.apply_fsm_mask(&mut enum_logits));
        let enum_probs = softmax(&enum_logits);
        assert_eq!(enum_probs[42], 0.0);
        assert!((enum_probs[21] + enum_probs[22] - 1.0).abs() < 1e-6);

        fsm.advance(22);
        assert_eq!(fsm.current_state(), 0);
        assert_eq!(fsm.telemetry.rule_completions, 2);

        // Overlapping trigger recovery: [10, 10, 11] must still trigger rule 1.
        fsm.reset();
        fsm.advance(10);
        fsm.advance(10);
        fsm.advance(11);
        let mut recovery_logits = vec![0.0_f32; vocab_size];
        recovery_logits[42] = 50.0;
        assert!(fsm.apply_fsm_mask(&mut recovery_logits));
        let rec_probs = softmax(&recovery_logits);
        assert!((rec_probs[12] - 1.0).abs() < 1e-6);
        assert_eq!(rec_probs[42], 0.0);
    }

    #[test]
    fn egm_residual_projector_is_deterministic_norm_bounded_and_sub_100us() {
        let d_model = 512;
        let max_norm = 0.75_f32;
        let projector = EgmResidualProjector::new(d_model, max_norm);

        let mut organ = EgmOrganDispatcher::new(DEFAULT_EGM_DIM);
        let mut key_vec = vec![0.0_f32; DEFAULT_EGM_DIM];
        for (i, slot) in key_vec.iter_mut().enumerate() {
            *slot = ((i % 29) as f32 - 14.0) * 0.25;
        }
        organ.bind_fact("cr3_invariant", &key_vec, vec![12, 13, 14]);

        let mut h_mid = vec![0.0_f32; d_model];
        for (i, slot) in h_mid.iter_mut().enumerate() {
            *slot = ((i % 13) as f32 - 6.0) * 0.1;
        }

        // Determinism + norm bound verification with large scale forcing clamp.
        let delta_a = projector.project_steering(&h_mid, &organ, 25.0);
        let delta_b = projector.project_steering(&h_mid, &organ, 25.0);
        assert_eq!(delta_a.len(), d_model);
        assert_eq!(delta_a, delta_b);

        let norm = l2_norm(&delta_a);
        assert!(
            norm > 0.0 && norm <= max_norm,
            "expected 0 < ||delta|| <= {max_norm}, got {norm}"
        );

        // Latency benchmark: average across 200 calls must be strictly < 100 us.
        let warmup = projector.project_steering(&h_mid, &organ, 1.0);
        std::hint::black_box(&warmup);

        let iters = 200u32;
        let start = Instant::now();
        for _ in 0..iters {
            let v = projector.project_steering(&h_mid, &organ, 1.0);
            std::hint::black_box(v);
        }
        let elapsed = start.elapsed();
        let per_call_us = elapsed.as_secs_f64() * 1_000_000.0 / (iters as f64);
        let budget_us = if cfg!(debug_assertions) { 500.0 } else { 100.0 };
        assert!(
            per_call_us < budget_us,
            "EgmResidualProjector::project_steering took {per_call_us:.2} us (expected < {budget_us} us)"
        );

        // Empty organ produces zero steering vector.
        let empty_organ = EgmOrganDispatcher::new(DEFAULT_EGM_DIM);
        let zero_delta = projector.project_steering(&h_mid, &empty_organ, 5.0);
        assert!(zero_delta.iter().all(|&x| x == 0.0));
    }
}

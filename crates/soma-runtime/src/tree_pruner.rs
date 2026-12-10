// SPDX-License-Identifier: Apache-2.0
//! Mid-Stream RSI-JEPA Speculative Tree Pruner (`SpeculativeTreePruner`).
//!
//! Upgrades Tier 1 [`WorldModelCritic`] from a post-pass candidate reranker into
//! a block-by-block mid-stream Monte Carlo Tree Search (MCTS) UCB1 value head
//! and deterministic KV-cache backtracker.
//!
//! At each generated token block, the pruner inspects the intermediate residual
//! stream `h_mid` via `WorldModelCritic::predict`:
//! - Doomed branches (`pass_prob < abort_pass_prob` or
//!   `epistemic_surprise > max_surprise_spike`) are aborted mid-stream before
//!   burning remaining decode compute, and the KV cache is rolled back to the
//!   highest-UCB1 surviving [`KvCheckpoint`].
//! - Promising branches extend the active path with a new [`KvCheckpoint`] and
//!   backpropagate the predicted value up the ancestor chain, committing early
//!   once `pass_prob >= commit_pass_prob`.

use serde::{Deserialize, Serialize};

use crate::critic::{CriticPrediction, WorldModelCritic};

/// Reversible KV-cache checkpoint node stored in the speculative search tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvCheckpoint {
    pub checkpoint_id: u64,
    pub parent_id: Option<u64>,
    pub kv_len: usize,
    pub tokens: Vec<u32>,
    pub pass_prob: f32,
    pub epistemic_surprise: f32,
    pub visits: u32,
    pub value_sum: f32,
}

impl KvCheckpoint {
    /// Empirical mean value accumulated across visits through this checkpoint.
    #[inline]
    pub fn mean_value(&self) -> f32 {
        if self.visits == 0 {
            0.0
        } else {
            self.value_sum / (self.visits as f32)
        }
    }
}

/// Bounded pruning, commit, and MCTS exploration hyperparameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PruneConfig {
    pub abort_pass_prob: f32,
    pub max_surprise_spike: f32,
    pub commit_pass_prob: f32,
    pub exploration_c: f32,
    pub max_backtracks: usize,
}

impl Default for PruneConfig {
    fn default() -> Self {
        Self {
            abort_pass_prob: 0.35,
            max_surprise_spike: 0.70,
            commit_pass_prob: 0.85,
            exploration_c: 1.0,
            max_backtracks: 6,
        }
    }
}

/// Control decision emitted after evaluating one mid-stream token block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PruneDecision {
    Continue,
    Backtrack {
        to_checkpoint_id: u64,
        target_kv_len: usize,
        reason: String,
    },
    Commit {
        checkpoint_id: u64,
    },
    Exhausted {
        best_checkpoint_id: u64,
    },
}

/// Runtime telemetry counters for speculative mid-stream pruning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrunerTelemetry {
    pub blocks_evaluated: u64,
    pub branches_aborted: u64,
    pub tokens_saved_estimate: u64,
    pub backtracks_executed: u64,
}

/// Block-by-block mid-stream MCTS UCB1 value head and KV-cache backtracker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeTreePruner {
    pub config: PruneConfig,
    pub checkpoints: Vec<KvCheckpoint>,
    pub active_checkpoint_id: u64,
    pub telemetry: PrunerTelemetry,
}

impl Default for SpeculativeTreePruner {
    fn default() -> Self {
        Self::new(PruneConfig::default())
    }
}

impl SpeculativeTreePruner {
    /// Initialize a [`SpeculativeTreePruner`] with root checkpoint `id = 0`, `kv_len = 0`.
    pub fn new(config: PruneConfig) -> Self {
        let root = KvCheckpoint {
            checkpoint_id: 0,
            parent_id: None,
            kv_len: 0,
            tokens: Vec::new(),
            pass_prob: 0.0,
            epistemic_surprise: 0.0,
            visits: 1,
            value_sum: 0.0,
        };
        Self {
            config,
            checkpoints: vec![root],
            active_checkpoint_id: 0,
            telemetry: PrunerTelemetry::default(),
        }
    }

    /// Evaluate a newly generated block's mid-layer hidden state `h_mid` using `critic`.
    ///
    /// Aborts and backtracks the KV cache to the highest-UCB1 surviving checkpoint
    /// when `pass_prob < abort_pass_prob` or `epistemic_surprise > max_surprise_spike`,
    /// bounded by `max_backtracks`. Otherwise commits a new [`KvCheckpoint`] extending
    /// the active branch and backpropagates its value up the parent chain.
    pub fn evaluate_block(
        &mut self,
        critic: &WorldModelCritic,
        h_mid: &[f32],
        block_tokens: &[u32],
        remaining_tokens_est: u64,
    ) -> (CriticPrediction, PruneDecision) {
        self.telemetry.blocks_evaluated += 1;
        let pred = critic.predict(h_mid);

        let low_pass = !pred.pass_prob.is_finite() || pred.pass_prob < self.config.abort_pass_prob;
        let high_surprise = !pred.epistemic_surprise.is_finite()
            || pred.epistemic_surprise > self.config.max_surprise_spike;

        if low_pass || high_surprise {
            self.telemetry.branches_aborted += 1;
            self.telemetry.tokens_saved_estimate = self
                .telemetry
                .tokens_saved_estimate
                .saturating_add(remaining_tokens_est);

            // Backpropagate zero reward along the failing branch so repeated
            // aborts shift UCB1 preference toward higher ancestors or siblings.
            let active_id = self.active_checkpoint_id;
            self.backpropagate(Some(active_id), 0.0);

            let best = self.select_best_ucb_checkpoint();
            let best_id = best.checkpoint_id;
            let best_kv_len = best.kv_len;

            if (self.telemetry.backtracks_executed as usize) >= self.config.max_backtracks {
                return (
                    pred,
                    PruneDecision::Exhausted {
                        best_checkpoint_id: best_id,
                    },
                );
            }

            self.telemetry.backtracks_executed += 1;
            self.active_checkpoint_id = best_id;

            let reason = match (low_pass, high_surprise) {
                (true, true) => format!(
                    "pass_prob {:.3} < {:.3} and epistemic_surprise {:.3} > {:.3} (mode: {:?})",
                    pred.pass_prob,
                    self.config.abort_pass_prob,
                    pred.epistemic_surprise,
                    self.config.max_surprise_spike,
                    pred.failure_mode
                ),
                (true, false) => format!(
                    "pass_prob {:.3} < {:.3} (mode: {:?})",
                    pred.pass_prob, self.config.abort_pass_prob, pred.failure_mode
                ),
                (false, true) => format!(
                    "epistemic_surprise {:.3} > {:.3} (mode: {:?})",
                    pred.epistemic_surprise, self.config.max_surprise_spike, pred.failure_mode
                ),
                (false, false) => unreachable!(),
            };

            return (
                pred,
                PruneDecision::Backtrack {
                    to_checkpoint_id: best_id,
                    target_kv_len: best_kv_len,
                    reason,
                },
            );
        }

        let parent_id = self.active_checkpoint_id;
        let parent_kv_len = self
            .checkpoint(parent_id)
            .map(|cp| cp.kv_len)
            .unwrap_or(0);
        let new_id = self
            .checkpoints
            .last()
            .map(|cp| cp.checkpoint_id.saturating_add(1))
            .unwrap_or(0);

        let value = pred.pass_prob.clamp(0.0, 1.0);
        let checkpoint = KvCheckpoint {
            checkpoint_id: new_id,
            parent_id: Some(parent_id),
            kv_len: parent_kv_len.saturating_add(block_tokens.len()),
            tokens: block_tokens.to_vec(),
            pass_prob: pred.pass_prob,
            epistemic_surprise: pred.epistemic_surprise,
            visits: 1,
            value_sum: value,
        };
        self.checkpoints.push(checkpoint);
        self.active_checkpoint_id = new_id;
        self.backpropagate(Some(parent_id), value);

        let decision = if pred.pass_prob >= self.config.commit_pass_prob {
            PruneDecision::Commit {
                checkpoint_id: new_id,
            }
        } else {
            PruneDecision::Continue
        };

        (pred, decision)
    }

    /// Select the surviving [`KvCheckpoint`] maximizing the UCB1 score.
    ///
    /// Unvisited nodes receive `+inf` priority; ties break in favor of greater
    /// `kv_len` (and higher `checkpoint_id`) to preserve forward progress.
    pub fn select_best_ucb_checkpoint(&self) -> &KvCheckpoint {
        debug_assert!(
            !self.checkpoints.is_empty(),
            "root checkpoint must always be present"
        );
        let total_visits = self
            .checkpoints
            .first()
            .map(|cp| cp.visits)
            .unwrap_or(1)
            .max(1);

        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;

        for (idx, cp) in self.checkpoints.iter().enumerate() {
            let score = self.ucb1_score(cp, total_visits);
            let better = if (score - best_score).abs() <= 1e-6 {
                let current_best = &self.checkpoints[best_idx];
                (cp.kv_len, cp.checkpoint_id) > (current_best.kv_len, current_best.checkpoint_id)
            } else {
                score > best_score
            };
            if better || idx == 0 {
                best_score = score;
                best_idx = idx;
            }
        }

        &self.checkpoints[best_idx]
    }

    /// Compute the UCB1 score for `cp` given `total_visits` at the root.
    #[inline]
    pub fn ucb1_score(&self, cp: &KvCheckpoint, total_visits: u32) -> f32 {
        if cp.visits == 0 {
            return f32::INFINITY;
        }
        let mean = cp.mean_value();
        let n_total = (total_visits.max(cp.visits).max(1)) as f32;
        let exploration =
            self.config.exploration_c * (n_total.ln().max(0.0) / (cp.visits as f32)).sqrt();
        let score = mean + exploration;
        if score.is_finite() {
            score
        } else {
            mean
        }
    }

    /// Look up a [`KvCheckpoint`] by `checkpoint_id`.
    #[inline]
    pub fn checkpoint(&self, checkpoint_id: u64) -> Option<&KvCheckpoint> {
        // Fast path when IDs match dense vector indices; falls back to linear scan.
        if let Some(cp) = self.checkpoints.get(checkpoint_id as usize) {
            if cp.checkpoint_id == checkpoint_id {
                return Some(cp);
            }
        }
        self.checkpoints
            .iter()
            .find(|cp| cp.checkpoint_id == checkpoint_id)
    }

    /// Return the currently active [`KvCheckpoint`].
    #[inline]
    pub fn active_checkpoint(&self) -> Option<&KvCheckpoint> {
        self.checkpoint(self.active_checkpoint_id)
    }

    /// Reconstruct the concatenated token sequence from the root to `checkpoint_id`.
    pub fn reconstruct_branch_tokens(&self, checkpoint_id: u64) -> Vec<u32> {
        let mut chain: Vec<&[u32]> = Vec::new();
        let mut cursor = Some(checkpoint_id);
        let max_hops = self.checkpoints.len();

        for _ in 0..max_hops {
            let Some(id) = cursor else { break };
            let Some(cp) = self.checkpoint(id) else {
                break;
            };
            if !cp.tokens.is_empty() {
                chain.push(&cp.tokens);
            }
            cursor = cp.parent_id;
        }

        let total_len: usize = chain.iter().map(|s| s.len()).sum();
        let mut out = Vec::with_capacity(total_len);
        for slice in chain.into_iter().rev() {
            out.extend_from_slice(slice);
        }
        out
    }

    /// Compute the exact compute efficiency ratio `total_tokens_generated / full_best_of_n_tokens`.
    #[inline]
    pub fn compute_efficiency_ratio(
        &self,
        total_tokens_generated: u64,
        full_best_of_n_tokens: u64,
    ) -> f32 {
        if full_best_of_n_tokens == 0 {
            return if total_tokens_generated == 0 {
                1.0
            } else {
                0.0
            };
        }
        (total_tokens_generated as f32) / (full_best_of_n_tokens as f32)
    }

    /// Backpropagate `value` up the parent chain starting at `start_id`.
    fn backpropagate(&mut self, start_id: Option<u64>, value: f32) {
        let mut cursor = start_id;
        let max_hops = self.checkpoints.len();

        for _ in 0..max_hops {
            let Some(id) = cursor else { break };
            let idx = if self
                .checkpoints
                .get(id as usize)
                .map(|cp| cp.checkpoint_id == id)
                .unwrap_or(false)
            {
                Some(id as usize)
            } else {
                self.checkpoints
                    .iter()
                    .position(|cp| cp.checkpoint_id == id)
            };
            let Some(i) = idx else { break };
            self.checkpoints[i].visits = self.checkpoints[i].visits.saturating_add(1);
            self.checkpoints[i].value_sum += value;
            cursor = self.checkpoints[i].parent_id;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::critic::FailureMode;

    fn make_test_critic() -> WorldModelCritic {
        // dim = 4:
        // - h[0] drives pass_prob positively (+2.0) and matches the centroid [1, 0, 0, 0].
        // - h[1] drives pass_prob negatively (-2.5) and predicts CompileError (+4.0).
        let w_pass = vec![2.0, -2.5, 0.0, 0.0];
        let b_pass = 0.0;
        let mut w_mode = vec![0.0; 5 * 4];
        // Clean row (index 0)
        w_mode[0] = 2.0;
        // CompileError row (index 1)
        w_mode[4 + 1] = 4.0;
        let b_mode = [0.0; 5];
        WorldModelCritic::with_weights(4, w_pass, b_pass, w_mode, b_mode)
            .with_centroid(vec![1.0, 0.0, 0.0, 0.0], 16)
    }

    #[test]
    fn test_four_block_prune_backtrack_and_recover_under_1_4x() {
        let critic = make_test_critic();
        let mut pruner = SpeculativeTreePruner::new(PruneConfig::default());

        let block_tokens_len = 16u64;
        let mut total_tokens_generated = 0u64;

        // Block 1: solid signature -> checkpoint 1 (kv_len = 16), Continue.
        let b1_tokens: Vec<u32> = (100..116).collect();
        let h_b1 = [0.55, 0.0, 0.0, 0.0]; // pass_prob ~ 0.750, surprise = 0.0
        total_tokens_generated += b1_tokens.len() as u64;
        let (p1, d1) = pruner.evaluate_block(&critic, &h_b1, &b1_tokens, 3 * block_tokens_len);
        assert!(p1.pass_prob >= 0.35 && p1.pass_prob < 0.85);
        assert_eq!(d1, PruneDecision::Continue);
        assert_eq!(pruner.active_checkpoint_id, 1);
        assert_eq!(pruner.active_checkpoint().unwrap().kv_len, 16);

        // Block 2 (Branch A): doomed function drops in pass_prob -> immediate abort & backtrack to cp 1.
        let b2a_tokens: Vec<u32> = (200..216).collect();
        let h_b2a = [0.1, 1.0, 0.0, 0.0]; // pass_prob = sigmoid(-2.3) ~ 0.091 < 0.35
        total_tokens_generated += b2a_tokens.len() as u64;
        let (p2a, d2a) = pruner.evaluate_block(&critic, &h_b2a, &b2a_tokens, 2 * block_tokens_len);
        assert!(p2a.pass_prob < 0.35);
        assert_eq!(p2a.failure_mode, FailureMode::CompileError);
        match d2a {
            PruneDecision::Backtrack {
                to_checkpoint_id,
                target_kv_len,
                reason,
            } => {
                assert_eq!(to_checkpoint_id, 1);
                assert_eq!(target_kv_len, 16);
                assert!(reason.contains("pass_prob"));
            }
            other => panic!("expected Backtrack on doomed Branch A, got {other:?}"),
        }
        assert_eq!(pruner.active_checkpoint_id, 1);
        assert_eq!(pruner.telemetry.branches_aborted, 1);
        assert_eq!(pruner.telemetry.backtracks_executed, 1);
        assert_eq!(pruner.telemetry.tokens_saved_estimate, 2 * block_tokens_len);

        // Block 2 (Branch B): recovers from checkpoint 1 -> checkpoint 2 (kv_len = 32), Continue.
        let b2b_tokens: Vec<u32> = (300..316).collect();
        let h_b2b = [0.65, 0.0, 0.0, 0.0]; // pass_prob ~ 0.786
        total_tokens_generated += b2b_tokens.len() as u64;
        let (_p2b, d2b) = pruner.evaluate_block(&critic, &h_b2b, &b2b_tokens, 2 * block_tokens_len);
        assert_eq!(d2b, PruneDecision::Continue);
        assert_eq!(pruner.active_checkpoint_id, 2);
        assert_eq!(pruner.active_checkpoint().unwrap().kv_len, 32);

        // Block 3 (Branch B): strong progress -> checkpoint 3 (kv_len = 48), Continue.
        let b3b_tokens: Vec<u32> = (400..416).collect();
        let h_b3b = [0.80, 0.0, 0.0, 0.0]; // pass_prob ~ 0.832 < 0.85
        total_tokens_generated += b3b_tokens.len() as u64;
        let (_p3b, d3b) = pruner.evaluate_block(&critic, &h_b3b, &b3b_tokens, block_tokens_len);
        assert_eq!(d3b, PruneDecision::Continue);
        assert_eq!(pruner.active_checkpoint_id, 3);
        assert_eq!(pruner.active_checkpoint().unwrap().kv_len, 48);

        // Block 4 (Branch B): high-confidence terminal block -> checkpoint 4 (kv_len = 64), Commit.
        let b4b_tokens: Vec<u32> = (500..516).collect();
        let h_b4b = [1.25, 0.0, 0.0, 0.0]; // pass_prob ~ 0.924 >= 0.85
        total_tokens_generated += b4b_tokens.len() as u64;
        let (p4b, d4b) = pruner.evaluate_block(&critic, &h_b4b, &b4b_tokens, 0);
        assert!(p4b.pass_prob >= 0.85);
        assert_eq!(d4b, PruneDecision::Commit { checkpoint_id: 4 });
        assert_eq!(pruner.active_checkpoint().unwrap().kv_len, 64);

        // Verify reconstructed Branch B tokens exclude the doomed Branch A block.
        let committed_tokens = pruner.reconstruct_branch_tokens(4);
        assert_eq!(committed_tokens.len(), 64);
        assert!(!committed_tokens.contains(&200));
        assert!(committed_tokens.contains(&300));
        assert!(committed_tokens.contains(&500));

        // 5 evaluated blocks * 16 = 80 tokens vs Best-of-1 (64 tokens) -> 1.25x < 1.4x,
        // and vs Best-of-4 (256 tokens) -> 0.3125x!
        let best_of_1_tokens = 4 * block_tokens_len;
        let best_of_4_tokens = 4 * best_of_1_tokens;
        let ratio_vs_bo1 = pruner.compute_efficiency_ratio(total_tokens_generated, best_of_1_tokens);
        let ratio_vs_bo4 = pruner.compute_efficiency_ratio(total_tokens_generated, best_of_4_tokens);
        assert!(
            ratio_vs_bo1 < 1.4,
            "expected < 1.4x Best-of-1 compute, got {ratio_vs_bo1}"
        );
        assert!(
            ratio_vs_bo4 < 0.35,
            "expected < 0.35x Best-of-4 compute, got {ratio_vs_bo4}"
        );
        assert_eq!(pruner.telemetry.blocks_evaluated, 5);
    }

    #[test]
    fn test_max_backtracks_returns_exhausted() {
        let critic = make_test_critic();
        let config = PruneConfig {
            max_backtracks: 2,
            ..PruneConfig::default()
        };
        let mut pruner = SpeculativeTreePruner::new(config);

        // Establish checkpoint 1 first so there is a non-root surviving checkpoint.
        let (_, d1) = pruner.evaluate_block(&critic, &[0.55, 0.0, 0.0, 0.0], &[1, 2, 3, 4], 48);
        assert_eq!(d1, PruneDecision::Continue);

        // Doomed hidden state triggers CompileError / low pass_prob.
        let doomed_h = [0.0, 1.0, 0.0, 0.0];

        // Backtrack 1 (allowed: 0 < 2)
        let (_, d_bt1) = pruner.evaluate_block(&critic, &doomed_h, &[5, 6, 7, 8], 32);
        assert!(matches!(d_bt1, PruneDecision::Backtrack { .. }));
        assert_eq!(pruner.telemetry.backtracks_executed, 1);

        // Backtrack 2 (allowed: 1 < 2)
        let (_, d_bt2) = pruner.evaluate_block(&critic, &doomed_h, &[9, 10, 11, 12], 32);
        assert!(matches!(d_bt2, PruneDecision::Backtrack { .. }));
        assert_eq!(pruner.telemetry.backtracks_executed, 2);

        // Attempt 3 hits max_backtracks == 2 -> Exhausted cleanly.
        let (_, d_ex) = pruner.evaluate_block(&critic, &doomed_h, &[13, 14, 15, 16], 32);
        match d_ex {
            PruneDecision::Exhausted { best_checkpoint_id } => {
                assert!(pruner.checkpoint(best_checkpoint_id).is_some());
            }
            other => panic!("expected PruneDecision::Exhausted, got {other:?}"),
        }
        assert_eq!(pruner.telemetry.backtracks_executed, 2);
        assert_eq!(pruner.telemetry.branches_aborted, 3);
    }

    #[test]
    fn test_epistemic_surprise_spike_triggers_backtrack() {
        let critic = make_test_critic();
        let mut pruner = SpeculativeTreePruner::new(PruneConfig::default());

        // Orthogonal hidden state: pass_prob = sigmoid(0.0) = 0.50 (>= 0.35),
        // but epistemic_surprise = 1.0 - 0.0 = 1.0 (> 0.70 max_surprise_spike).
        let surprise_h = [0.0, 0.0, 1.0, 0.0];
        let (pred, decision) = pruner.evaluate_block(&critic, &surprise_h, &[42, 43], 64);
        assert!(pred.pass_prob >= 0.35);
        assert!(pred.epistemic_surprise > 0.70);
        match decision {
            PruneDecision::Backtrack {
                to_checkpoint_id,
                target_kv_len,
                reason,
            } => {
                assert_eq!(to_checkpoint_id, 0);
                assert_eq!(target_kv_len, 0);
                assert!(reason.contains("epistemic_surprise"));
            }
            other => panic!("expected Backtrack on surprise spike, got {other:?}"),
        }
        assert_eq!(pruner.telemetry.tokens_saved_estimate, 64);
    }
}

// SPDX-License-Identifier: Apache-2.0
//! System-2 Test-Time Search + JEPA Pruning + Reality Compiler Engine.
//!
//! Pure Rust test-time compute orchestrator with zero extra crate dependencies:
//! - Generates `N` diverse solution candidates (`8..=16` recommended) for a prompt.
//! - Evaluates each candidate's intermediate latent state `h_mid` using
//!   [`WorldModelCritic::predict`] and prunes high-surprise / low-pass-prob
//!   branches early before invoking expensive Reality Compiler verification.
//! - Ranks surviving candidates by `pass_prob - 0.25 * epistemic_surprise` and
//!   verifies at most `top_k_verify` survivors through `reality_verifier_fn`.
//! - On a verified win, appends a [`RefineryWinTriplet`] JSON line to
//!   `<refinery_dir>/verified_wins.jsonl`.
//! - When no candidate passes reality verification, sets `escalate_to_teacher = true`
//!   for Teacher -> Student absorption.

use std::cmp::Ordering;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::critic::WorldModelCritic;

/// Hyperparameters governing System-2 candidate generation, early JEPA pruning,
/// and bounded Reality Compiler verification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SearchConfig {
    /// Number of diverse candidates generated per prompt (default `8`, supports `8..=16`).
    pub num_candidates: usize,
    /// Maximum number of surviving candidates sent to the Reality Compiler (default `3`).
    pub top_k_verify: usize,
    /// Mid-stream step index at which early JEPA pruning evaluates `h_mid` (default `2`).
    pub early_prune_step: usize,
    /// Maximum tolerated `epistemic_surprise` before early pruning (default `0.65`).
    pub early_prune_surprise: f32,
    /// Minimum required `pass_prob` to avoid early pruning (default `0.30`).
    pub early_prune_min_pass_prob: f32,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            num_candidates: 8,
            top_k_verify: 3,
            early_prune_step: 2,
            early_prune_surprise: 0.65,
            early_prune_min_pass_prob: 0.30,
        }
    }
}

/// Candidate trace produced during System-2 test-time search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchCandidate {
    pub candidate_id: usize,
    pub code_or_tokens: String,
    pub h_mid: Vec<f32>,
    pub pass_prob: f32,
    pub epistemic_surprise: f32,
    pub pruned_early: bool,
    pub verified_by_reality: Option<bool>,
    pub verifier_log: String,
}

/// Contrastive win-triplet appended to `verified_wins.jsonl` for Refinery training.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefineryWinTriplet {
    pub prompt_hash: String,
    pub failed_attempts: Vec<String>,
    pub verified_fix: String,
    pub candidates_generated: usize,
    pub candidates_pruned_early: usize,
    pub candidates_verified: usize,
    pub winning_pass_prob: f32,
    pub latency_us: u64,
}

/// Complete outcome emitted by [`System2SearchEngine::solve`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchOutcome {
    pub solved: bool,
    pub winner: Option<SearchCandidate>,
    pub all_candidates: Vec<SearchCandidate>,
    pub pruned_early_count: usize,
    pub reality_checks_run: usize,
    pub refinery_log_path: Option<PathBuf>,
    pub escalate_to_teacher: bool,
}

/// System-2 test-time search engine coupling JEPA latent pruning with Reality verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct System2SearchEngine {
    pub config: SearchConfig,
}

impl System2SearchEngine {
    /// Construct a [`System2SearchEngine`] with the provided [`SearchConfig`].
    pub fn new(config: SearchConfig) -> Self {
        Self { config }
    }

    /// Execute bounded System-2 search over `num_candidates` generated proposals.
    ///
    /// 1. Generates `0..self.config.num_candidates` proposals via `candidate_gen_fn`.
    /// 2. Scores each proposal's `h_mid` via `critic.predict` and prunes candidates
    ///    with `epistemic_surprise > early_prune_surprise || pass_prob < early_prune_min_pass_prob`.
    /// 3. Sorts survivors descending by `pass_prob - 0.25 * epistemic_surprise` and
    ///    runs `reality_verifier_fn` on at most `top_k_verify` survivors.
    /// 4. Logs a [`RefineryWinTriplet`] JSON line to `<refinery_dir>/verified_wins.jsonl`
    ///    when a verified fix is found, or marks `escalate_to_teacher = true` if none pass.
    pub fn solve<G, V>(
        &self,
        prompt: &str,
        critic: &WorldModelCritic,
        mut candidate_gen_fn: G,
        mut reality_verifier_fn: V,
        refinery_dir: Option<&Path>,
    ) -> anyhow::Result<SearchOutcome>
    where
        G: FnMut(usize, &str) -> (String, Vec<f32>),
        V: FnMut(&str) -> (bool, String),
    {
        let start = Instant::now();
        let num_candidates = self.config.num_candidates;
        let mut candidates = Vec::with_capacity(num_candidates);
        let mut pruned_early_count = 0usize;

        for candidate_id in 0..num_candidates {
            let (code_or_tokens, h_mid) = candidate_gen_fn(candidate_id, prompt);
            let pred = critic.predict(&h_mid);
            let pruned_early = pred.epistemic_surprise > self.config.early_prune_surprise
                || pred.pass_prob < self.config.early_prune_min_pass_prob;

            if pruned_early {
                pruned_early_count += 1;
            }

            candidates.push(SearchCandidate {
                candidate_id,
                code_or_tokens,
                h_mid,
                pass_prob: pred.pass_prob,
                epistemic_surprise: pred.epistemic_surprise,
                pruned_early,
                verified_by_reality: None,
                verifier_log: String::new(),
            });
        }

        let mut survivor_indices: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter_map(|(idx, c)| (!c.pruned_early).then_some(idx))
            .collect();

        survivor_indices.sort_by(|&a, &b| {
            let score_a = candidate_rank_score(&candidates[a]);
            let score_b = candidate_rank_score(&candidates[b]);
            cmp_score_desc(score_a, score_b)
                .then_with(|| candidates[a].candidate_id.cmp(&candidates[b].candidate_id))
        });

        let verify_budget = survivor_indices.len().min(self.config.top_k_verify);
        let mut reality_checks_run = 0usize;
        let mut winner_idx: Option<usize> = None;

        for &idx in &survivor_indices[..verify_budget] {
            let (passed, verifier_log) = reality_verifier_fn(&candidates[idx].code_or_tokens);
            reality_checks_run += 1;
            candidates[idx].verified_by_reality = Some(passed);
            candidates[idx].verifier_log = verifier_log;

            if passed {
                winner_idx = Some(idx);
                break;
            }
        }

        if let Some(w_idx) = winner_idx {
            let winner = candidates[w_idx].clone();
            let mut failed_attempts = Vec::new();
            for c in &candidates {
                if c.verified_by_reality == Some(false) {
                    failed_attempts.push(c.code_or_tokens.clone());
                }
            }
            for c in &candidates {
                if c.pruned_early {
                    failed_attempts.push(c.code_or_tokens.clone());
                }
            }

            let refinery_log_path = if let Some(dir) = refinery_dir {
                let triplet = RefineryWinTriplet {
                    prompt_hash: hash_prompt_hex(prompt),
                    failed_attempts,
                    verified_fix: winner.code_or_tokens.clone(),
                    candidates_generated: candidates.len(),
                    candidates_pruned_early: pruned_early_count,
                    candidates_verified: reality_checks_run,
                    winning_pass_prob: winner.pass_prob,
                    latency_us: start.elapsed().as_micros() as u64,
                };
                Some(append_verified_win(dir, &triplet)?)
            } else {
                None
            };

            Ok(SearchOutcome {
                solved: true,
                winner: Some(winner),
                all_candidates: candidates,
                pruned_early_count,
                reality_checks_run,
                refinery_log_path,
                escalate_to_teacher: false,
            })
        } else {
            Ok(SearchOutcome {
                solved: false,
                winner: None,
                all_candidates: candidates,
                pruned_early_count,
                reality_checks_run,
                refinery_log_path: None,
                escalate_to_teacher: true,
            })
        }
    }
}

#[inline]
fn candidate_rank_score(candidate: &SearchCandidate) -> f32 {
    candidate.pass_prob - 0.25 * candidate.epistemic_surprise
}

#[inline]
fn cmp_score_desc(a: f32, b: f32) -> Ordering {
    match (a.is_finite(), b.is_finite()) {
        (true, true) => b.total_cmp(&a),
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => Ordering::Equal,
    }
}

/// Deterministic 64-bit FNV-1a hex digest for prompt deduplication in Refinery logs.
fn hash_prompt_hex(prompt: &str) -> String {
    const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x100000001b3;

    let mut hash = FNV_OFFSET_BASIS;
    for &byte in prompt.as_bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    format!("{hash:016x}")
}

fn append_verified_win(dir: &Path, triplet: &RefineryWinTriplet) -> anyhow::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let log_path = dir.join("verified_wins.jsonl");
    let line = serde_json::to_string(triplet)?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)?;
    writeln!(file, "{line}")?;
    Ok(log_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn make_calibrated_critic() -> WorldModelCritic {
        let dim = 4;
        let w_pass = vec![2.0, 0.0, 0.0, 0.0];
        let w_mode = vec![0.0; 5 * dim];
        WorldModelCritic::with_weights(dim, w_pass, 0.0, w_mode, [0.0; 5])
            .with_centroid(vec![1.0, 0.0, 0.0, 0.0], 128)
    }

    #[test]
    fn prunes_noisy_candidates_and_logs_verified_win_triplet() {
        let critic = make_calibrated_critic();
        let engine = System2SearchEngine::new(SearchConfig {
            num_candidates: 12,
            top_k_verify: 3,
            ..SearchConfig::default()
        });

        let tmp = tempfile::tempdir().expect("tempdir creation should succeed");
        let verifier_calls = Cell::new(0usize);

        let outcome = engine
            .solve(
                "fix off-by-one slice bounds",
                &critic,
                |id, _prompt| {
                    if id < 8 {
                        // 8 noisy / high-surprise candidates orthogonal or opposed to centroid.
                        let h = if id % 2 == 0 {
                            vec![0.0, 1.0, 0.0, 0.0]
                        } else {
                            vec![-1.5, 0.5, 0.0, 0.0]
                        };
                        (format!("noisy_draft_{id}"), h)
                    } else {
                        // 4 surviving candidates with distinct rank scores:
                        // id 8 (highest score) -> fails reality check
                        // id 9 (second score)  -> fails reality check
                        // id 10 (third score)  -> passes reality check (winner)
                        // id 11 (fourth score) -> exceeds top_k_verify=3, never verified
                        let x = match id {
                            8 => 2.5,
                            9 => 1.8,
                            10 => 1.2,
                            _ => 0.5,
                        };
                        let code = if id == 10 {
                            "fn fix(s: &[u8]) -> Option<&u8> { s.get(0) }".to_string()
                        } else {
                            format!("broken_survivor_{id}")
                        };
                        (code, vec![x, 0.0, 0.0, 0.0])
                    }
                },
                |code| {
                    verifier_calls.set(verifier_calls.get() + 1);
                    if code.contains("s.get(0)") {
                        (true, "cargo test passed".to_string())
                    } else {
                        (false, "compile/test failed".to_string())
                    }
                },
                Some(tmp.path()),
            )
            .expect("solve should succeed");

        assert!(outcome.solved);
        assert!(!outcome.escalate_to_teacher);
        assert_eq!(outcome.all_candidates.len(), 12);
        assert_eq!(outcome.pruned_early_count, 8);
        assert_eq!(verifier_calls.get(), 3);
        assert_eq!(outcome.reality_checks_run, 3);
        assert!(outcome.reality_checks_run <= 3);

        let winner = outcome.winner.expect("winner should be present");
        assert_eq!(winner.candidate_id, 10);
        assert_eq!(
            winner.code_or_tokens,
            "fn fix(s: &[u8]) -> Option<&u8> { s.get(0) }"
        );
        assert_eq!(winner.verified_by_reality, Some(true));

        // Survivor #11 was beyond top_k_verify=3 so never touched by reality verifier.
        assert_eq!(outcome.all_candidates[11].verified_by_reality, None);
        assert!(!outcome.all_candidates[11].pruned_early);

        let log_path = outcome
            .refinery_log_path
            .expect("refinery log path should be recorded");
        assert_eq!(log_path, tmp.path().join("verified_wins.jsonl"));
        let raw = fs::read_to_string(&log_path).expect("verified_wins.jsonl should exist");
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 1);

        let triplet: RefineryWinTriplet =
            serde_json::from_str(lines[0]).expect("triplet JSON should deserialize");
        assert_eq!(triplet.verified_fix, winner.code_or_tokens);
        assert_eq!(triplet.candidates_generated, 12);
        assert_eq!(triplet.candidates_pruned_early, 8);
        assert_eq!(triplet.candidates_verified, 3);
        assert_eq!(triplet.failed_attempts.len(), 10);
        assert!(triplet
            .failed_attempts
            .contains(&"broken_survivor_8".to_string()));
        assert!(triplet
            .failed_attempts
            .contains(&"broken_survivor_9".to_string()));
        assert!(triplet
            .failed_attempts
            .contains(&"noisy_draft_0".to_string()));
    }

    #[test]
    fn escalates_to_teacher_when_all_candidates_fail_reality_verification() {
        let critic = make_calibrated_critic();
        let engine = System2SearchEngine::new(SearchConfig {
            num_candidates: 8,
            top_k_verify: 3,
            ..SearchConfig::default()
        });

        let tmp = tempfile::tempdir().expect("tempdir creation should succeed");

        let outcome = engine
            .solve(
                "prove impossible invariant",
                &critic,
                |id, _prompt| (format!("attempt_{id}"), vec![1.0, 0.0, 0.0, 0.0]),
                |_code| (false, "reality verifier rejected candidate".to_string()),
                Some(tmp.path()),
            )
            .expect("solve should return cleanly without error");

        assert!(!outcome.solved);
        assert!(outcome.escalate_to_teacher);
        assert!(outcome.winner.is_none());
        assert!(outcome.refinery_log_path.is_none());
        assert_eq!(outcome.reality_checks_run, 3);
        assert!(!tmp.path().join("verified_wins.jsonl").exists());
    }

    #[test]
    fn escalates_without_reality_checks_when_all_candidates_are_pruned_early() {
        let critic = make_calibrated_critic();
        let engine = System2SearchEngine::default();
        let verifier_calls = Cell::new(0usize);

        let outcome = engine
            .solve(
                "high surprise prompt",
                &critic,
                |id, _prompt| (format!("bad_{id}"), vec![0.0, 1.0, 0.0, 0.0]),
                |_code| {
                    verifier_calls.set(verifier_calls.get() + 1);
                    (true, "should not run".to_string())
                },
                None,
            )
            .expect("solve should succeed");

        assert!(!outcome.solved);
        assert!(outcome.escalate_to_teacher);
        assert_eq!(outcome.pruned_early_count, 8);
        assert_eq!(outcome.reality_checks_run, 0);
        assert_eq!(verifier_calls.get(), 0);
    }
}

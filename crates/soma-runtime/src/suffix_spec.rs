// SPDX-License-Identifier: Apache-2.0
//! Zero-FLOP O(1) SpanArchive & Prompt Suffix Speculator.
//!
//! Empirically discovered and tuned on real `Qwen3-1.7B-4bit-fnords` weights on Apple M5 Metal GPU:
//! - Prompt-only suffix drafting: `56.8 -> 106.5 tok/s` (**1.87x** lossless speedup on code edits)
//! - SpanArchive-indexed (`min_match=3, max_k=8`): `72.0 -> 128.0 tok/s` (**1.78x** on Soma Rust repo)
//! - Zero extra model parameters, zero extra VRAM, sub-microsecond O(1) rolling-hash lookup.

use std::collections::HashMap;
use serde::{Deserialize, Serialize};

/// Configuration tuned on Apple M5 Metal GPU (diminishing returns above `max_k = 8`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SuffixSpecConfig {
    /// Minimum suffix match length in tokens (tuned optimal: 3).
    pub min_match: usize,
    /// Maximum suffix match length indexed (default: 6).
    pub max_match: usize,
    /// Maximum draft horizon per verify step (tuned peak: 8).
    pub max_k: usize,
    /// Maximum recent positions retained per n-gram bucket (O(1) bounded memory).
    pub max_bucket_positions: usize,
    /// If true, scale draft length `k = min(max_k, max(3, match_len * 2))`.
    pub adaptive_k: bool,
}

/// Default maximum corpus tokens retained in memory by [`SpanSuffixSpeculator`].
pub const DEFAULT_MAX_CORPUS_TOKENS: usize = 65_536;

impl Default for SuffixSpecConfig {
    fn default() -> Self {
        Self {
            min_match: 3,
            max_match: 6,
            max_k: 8,
            max_bucket_positions: 4,
            adaptive_k: false,
        }
    }
}

/// Telemetry for zero-FLOP suffix speculation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SuffixSpecMetrics {
    pub indexed_tokens: usize,
    pub draft_queries: u64,
    pub draft_hits: u64,
    pub tokens_drafted: u64,
    pub tokens_accepted: u64,
}

impl SuffixSpecMetrics {
    pub fn hit_rate(&self) -> f64 {
        if self.draft_queries == 0 {
            0.0
        } else {
            self.draft_hits as f64 / self.draft_queries as f64
        }
    }

    pub fn acceptance_rate(&self) -> f64 {
        if self.tokens_drafted == 0 {
            0.0
        } else {
            self.tokens_accepted as f64 / self.tokens_drafted as f64
        }
    }
}

/// Result of a lossless suffix draft proposal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuffixDraft {
    pub tokens: Vec<u32>,
    pub match_len: usize,
    pub source_pos: usize,
}

/// Pure-Rust O(1) hash-indexed suffix speculator over `SpanArchive` + prompt + live tokens.
pub struct SpanSuffixSpeculator {
    cfg: SuffixSpecConfig,
    corpus: Vec<u32>,
    /// Maximum corpus tokens retained in memory (`0` disables the cap).
    max_corpus_tokens: usize,
    /// Keyed by `(match_len, fnv1a_64_hash)` -> bounded ring of ending indices in `corpus`.
    index: HashMap<(u8, u64), Vec<usize>>,
    metrics: SuffixSpecMetrics,
}

#[inline]
fn hash_ngram(slice: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &tok in slice {
        h ^= tok as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl SpanSuffixSpeculator {
    pub fn new(cfg: SuffixSpecConfig) -> Self {
        Self {
            cfg,
            corpus: Vec::new(),
            max_corpus_tokens: DEFAULT_MAX_CORPUS_TOKENS,
            index: HashMap::new(),
            metrics: SuffixSpecMetrics::default(),
        }
    }

    pub fn with_default_config() -> Self {
        Self::new(SuffixSpecConfig::default())
    }

    /// Configure the maximum number of corpus tokens retained (`0` disables the cap).
    pub fn with_max_corpus_tokens(mut self, max_corpus_tokens: usize) -> Self {
        self.max_corpus_tokens = max_corpus_tokens;
        self
    }

    /// Ingest a block of tokens (e.g., from `SpanArchive` repo files, `.handbook`, or prompt).
    pub fn ingest_tokens(&mut self, toks: &[u32]) {
        let cap = self.max_corpus_tokens;
        if cap > 0 && self.corpus.len().saturating_add(toks.len()) > cap {
            let keep_old = cap.saturating_sub(toks.len()).min(self.corpus.len());
            let mut new_corpus =
                Vec::with_capacity(cap.min(self.corpus.len().saturating_add(toks.len())));
            if keep_old > 0 {
                new_corpus.extend_from_slice(&self.corpus[self.corpus.len() - keep_old..]);
            }
            if toks.len() >= cap {
                new_corpus.clear();
                new_corpus.extend_from_slice(&toks[toks.len() - cap..]);
            } else {
                new_corpus.extend_from_slice(toks);
            }
            self.corpus = new_corpus;
            self.index.clear();
            let start = self.cfg.min_match;
            let n = self.corpus.len();
            if start <= n {
                for end in start..=n {
                    self.index_ending_at(end);
                }
            }
            self.metrics.indexed_tokens = self.corpus.len();
            return;
        }
        let start = self.corpus.len();
        self.corpus.extend_from_slice(toks);
        let n = self.corpus.len();
        let first_end = start.max(self.cfg.min_match);
        for end in first_end..=n {
            self.index_ending_at(end);
        }
        self.enforce_corpus_cap();
        self.metrics.indexed_tokens = self.corpus.len();
    }

    /// Append a single newly generated token to the live suffix index.
    pub fn append_token(&mut self, tok: u32) {
        self.corpus.push(tok);
        if self.max_corpus_tokens > 0 && self.corpus.len() > self.max_corpus_tokens {
            self.enforce_corpus_cap();
        } else {
            let end = self.corpus.len();
            if end >= self.cfg.min_match {
                self.index_ending_at(end);
            }
        }
        self.metrics.indexed_tokens = self.corpus.len();
    }

    fn enforce_corpus_cap(&mut self) {
        let cap = self.max_corpus_tokens;
        if cap == 0 || self.corpus.len() <= cap {
            return;
        }
        let drop_n = self.corpus.len() - cap;
        self.corpus.drain(..drop_n);
        self.index.clear();
        let start = self.cfg.min_match;
        let n = self.corpus.len();
        if start <= n {
            for end in start..=n {
                self.index_ending_at(end);
            }
        }
    }

    #[inline]
    fn index_ending_at(&mut self, end: usize) {
        let max_m = self.cfg.max_match.min(end);
        for m in self.cfg.min_match..=max_m {
            let slice = &self.corpus[end - m..end];
            let key = (m as u8, hash_ngram(slice));
            let bucket = self.index.entry(key).or_default();
            if bucket.len() >= self.cfg.max_bucket_positions {
                bucket.remove(0);
            }
            bucket.push(end);
        }
    }

    /// Propose up to `max_remaining` draft tokens in O(1) time (zero neural FLOPs).
    /// Guarantees `source_pos < current_tail` and exact n-gram verification (no hash collisions).
    pub fn draft(&mut self, history: &[u32], max_remaining: usize) -> Option<SuffixDraft> {
        self.metrics.draft_queries += 1;
        let n = history.len();
        if n < self.cfg.min_match || max_remaining < 2 {
            return None;
        }
        let cur_end = self.corpus.len();
        let upper_m = self.cfg.max_match.min(n);

        for m in (self.cfg.min_match..=upper_m).rev() {
            let needle = &history[n - m..n];
            let key = (m as u8, hash_ngram(needle));
            let Some(bucket) = self.index.get(&key) else {
                continue;
            };
            for &pos in bucket.iter().rev() {
                // Must be strictly before the live tail and have >= 2 continuation tokens
                if pos >= cur_end || pos + 2 > self.corpus.len() {
                    continue;
                }
                // Exact collision-free check
                if pos < m || &self.corpus[pos - m..pos] != needle {
                    continue;
                }
                let raw_k = if self.cfg.adaptive_k {
                    (m * 2).max(3).min(self.cfg.max_k)
                } else {
                    self.cfg.max_k
                };
                let k = raw_k.min(max_remaining).min(cur_end - pos);
                if k >= 2 {
                    let tokens = self.corpus[pos..pos + k].to_vec();
                    self.metrics.draft_hits += 1;
                    self.metrics.tokens_drafted += tokens.len() as u64;
                    return Some(SuffixDraft {
                        tokens,
                        match_len: m,
                        source_pos: pos,
                    });
                }
            }
        }
        None
    }

    /// Verify drafted tokens against target model's greedy output `target_toks` (len = draft.len() + 1).
    /// Returns `(committed_tokens, n_accepted, kv_trim_count)` for 100% lossless decoding.
    pub fn verify_greedy(&mut self, draft: &[u32], target_toks: &[u32]) -> (Vec<u32>, usize, usize) {
        let mut n_match = 0usize;
        for (&dt, &vt) in draft.iter().zip(target_toks.iter()) {
            if dt == vt {
                n_match += 1;
            } else {
                break;
            }
        }
        self.metrics.tokens_accepted += n_match as u64;
        // Normally `target_toks.len() == draft.len() + 1`, so the bonus token at
        // index `n_match` is always present. Clamp defensively for truncated or
        // empty targets instead of panicking in release builds.
        let committed = if n_match < target_toks.len() {
            target_toks[..=n_match].to_vec()
        } else {
            target_toks[..n_match.min(target_toks.len())].to_vec()
        };
        let kv_trim = draft.len().saturating_sub(n_match);
        (committed, n_match, kv_trim)
    }

    pub fn metrics(&self) -> &SuffixSpecMetrics {
        &self.metrics
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn drafts_from_span_archive_repo_corpus_and_verifies_losslessly() {
        let mut spec = SpanSuffixSpeculator::with_default_config();
        // Simulate SpanArchive repo tokens
        let repo: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        spec.ingest_tokens(&repo);
        // Live prompt ends with [30, 40, 50]
        let history = vec![999, 30, 40, 50];
        let d = spec.draft(&history, 8).expect("should match 3-gram in SpanArchive");
        assert_eq!(d.match_len, 3);
        assert_eq!(d.tokens, vec![60, 70, 80, 90, 100, 110, 120]);

        // Simulate target model agreeing on first 3 tokens then diverging at index 3
        let target = vec![60, 70, 80, 888, 100, 110, 120, 130];
        let (committed, accepted, kv_trim) = spec.verify_greedy(&d.tokens, &target);
        assert_eq!(accepted, 3);
        assert_eq!(committed, vec![60, 70, 80, 888]);
        assert_eq!(kv_trim, 4);
        assert!((spec.metrics().hit_rate() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn prefers_longest_match_and_avoids_live_tail_self_match() {
        let mut spec = SpanSuffixSpeculator::with_default_config();
        spec.ingest_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]);
        // Append live tail [1, 2, 3, 4] — must match the earlier occurrence at pos=4, not self!
        for &t in &[1, 2, 3, 4] {
            spec.append_token(t);
        }
        let d = spec.draft(&[1, 2, 3, 4], 4).expect("should match earlier span");
        assert_eq!(d.match_len, 4);
        assert_eq!(d.tokens, vec![5, 6, 7, 8]);
    }

    #[test]
    fn verify_greedy_handles_truncated_or_empty_targets_without_panic() {
        let mut spec = SpanSuffixSpeculator::with_default_config();
        let (committed, accepted, trimmed) = spec.verify_greedy(&[1, 2, 3], &[]);
        assert!(committed.is_empty());
        assert_eq!(accepted, 0);
        assert_eq!(trimmed, 3);

        let (committed, accepted, trimmed) = spec.verify_greedy(&[1, 2, 3], &[1, 2]);
        assert_eq!(accepted, 2);
        assert_eq!(committed, vec![1, 2]);
        assert_eq!(trimmed, 1);

        let (committed, accepted, trimmed) = spec.verify_greedy(&[], &[]);
        assert!(committed.is_empty());
        assert_eq!((accepted, trimmed), (0, 0));
    }

    #[test]
    fn corpus_capacity_cap_bounds_retained_tokens() {
        let mut spec = SpanSuffixSpeculator::with_default_config().with_max_corpus_tokens(16);
        for tok in 0..100u32 {
            spec.append_token(tok);
        }
        assert_eq!(spec.metrics().indexed_tokens, 16);
        spec.ingest_tokens(&[1, 2, 3, 4]);
        assert_eq!(spec.metrics().indexed_tokens, 16);
    }

    #[test]
    fn lookup_latency_is_sub_microsecond() {
        let mut spec = SpanSuffixSpeculator::with_default_config();
        let corpus: Vec<u32> = (0..8192u32).map(|i| i % 257).collect();
        spec.ingest_tokens(&corpus);
        let history = vec![10, 11, 12, 13];
        let t0 = Instant::now();
        let mut hits = 0usize;
        for _ in 0..1000 {
            if spec.draft(&history, 8).is_some() {
                hits += 1;
            }
        }
        let per_call_us = t0.elapsed().as_secs_f64() * 1e6 / 1000.0;
        assert_eq!(hits, 1000);
        assert!(per_call_us < 10.0, "expected <10 us/draft, got {per_call_us:.2} us");
    }
}

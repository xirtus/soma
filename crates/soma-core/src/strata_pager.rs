// SPDX-License-Identifier: Apache-2.0
//! Strata-style MoE expert and Tier-2 `.organ`/`.craft` demand-paging primitives.
//!
//! `no_std` over `alloc`, pure Rust, bounded memory, deterministic execution:
//!
//! - [`plan_coalesced_reads`] aligns requested byte ranges to 4 KiB (`4096`-byte)
//!   boundaries and merges contiguous or within-gap requests into sequential DMA bursts.
//! - [`TinyLfuExpertCache`] implements a fixed-capacity W-TinyLFU cache (4-bit
//!   Count-Min Sketch with periodic halving + Window LRU + Segmented LRU main cache)
//!   tracking `(layer, expert_id)` slots.
//! - [`schedule_expert_centric_prefill`] groups a batch of token-to-expert routing
//!   decisions by `(layer, expert_id)` so each resident/paged expert is loaded once
//!   per layer per batch instead of once per token.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

/// Hardware DMA / NVMe / SexOS `sext` page alignment in bytes (4 KiB).
pub const PAGE_BYTES: u64 = 4096;

/// Default maximum hole size between two aligned blocks that will still be merged
/// into a single sequential DMA burst (one 4 KiB page).
pub const DEFAULT_MAX_GAP_BYTES: u64 = 4096;

/// Align `offset` down to the nearest 4 KiB boundary.
#[inline]
pub const fn align_down_4k(offset: u64) -> u64 {
    offset & !(PAGE_BYTES - 1)
}

/// Align `offset` up to the nearest 4 KiB boundary. Values whose rounded-up
/// result would overflow `u64` clamp to the largest 4 KiB-aligned value so the
/// alignment invariant always holds; callers that must cover the original
/// extent should check for overflow themselves.
#[inline]
pub const fn align_up_4k(offset: u64) -> u64 {
    let rem = offset & (PAGE_BYTES - 1);
    if rem == 0 {
        offset
    } else {
        let add = PAGE_BYTES - rem;
        if offset > u64::MAX - add {
            !(PAGE_BYTES - 1)
        } else {
            offset + add
        }
    }
}

/// A requested byte extent belonging to one expert or Tier-2 organ/craft asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertBlockRequest {
    pub offset_bytes: u64,
    pub len_bytes: u64,
    pub expert_id: u32,
}

/// A single 4 KiB-aligned sequential DMA read covering one or more expert blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoalescedRead {
    pub offset_bytes: u64,
    pub len_bytes: u64,
    pub expert_ids: Vec<u32>,
}

/// Sort requested `(offset_bytes, len_bytes, expert_id)` blocks and coalesce adjacent
/// or near-adjacent ranges (gap `<= max_gap_bytes`) into 4 KiB-aligned sequential reads.
///
/// Zero-length requests are ignored. Every emitted [`CoalescedRead`] satisfies
/// `offset_bytes % 4096 == 0`, `len_bytes % 4096 == 0`, and `len_bytes > 0`.
pub fn plan_coalesced_reads(
    requests: &[ExpertBlockRequest],
    max_gap_bytes: u64,
) -> Vec<CoalescedRead> {
    let mut normalized: Vec<(u64, u64, u32)> = Vec::with_capacity(requests.len());
    for req in requests {
        if req.len_bytes == 0 {
            continue;
        }
        let Some(raw_end) = req.offset_bytes.checked_add(req.len_bytes) else {
            continue;
        };
        let start = align_down_4k(req.offset_bytes);
        let rem = raw_end & (PAGE_BYTES - 1);
        let end = if rem == 0 {
            raw_end
        } else {
            match raw_end.checked_add(PAGE_BYTES - rem) {
                Some(end) => end,
                None => continue,
            }
        };
        if end > start && end % PAGE_BYTES == 0 {
            normalized.push((start, end, req.expert_id));
        }
    }
    if normalized.is_empty() {
        return Vec::new();
    }

    normalized.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    let aligned_gap = align_down_4k(max_gap_bytes);
    let mut out: Vec<CoalescedRead> = Vec::new();

    let (mut cur_start, mut cur_end, first_id) = normalized[0];
    let mut cur_ids = vec![first_id];

    for &(start, end, expert_id) in &normalized[1..] {
        if start <= cur_end.saturating_add(aligned_gap) {
            if end > cur_end {
                cur_end = end;
            }
            if !cur_ids.contains(&expert_id) {
                cur_ids.push(expert_id);
            }
        } else {
            out.push(CoalescedRead {
                offset_bytes: cur_start,
                len_bytes: cur_end - cur_start,
                expert_ids: cur_ids,
            });
            cur_start = start;
            cur_end = end;
            cur_ids = vec![expert_id];
        }
    }

    out.push(CoalescedRead {
        offset_bytes: cur_start,
        len_bytes: cur_end - cur_start,
        expert_ids: cur_ids,
    });
    out
}

/// Unique identifier for a cached expert or Tier-2 organ/craft slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert_id: u32,
}

impl ExpertKey {
    /// Construct a key for `(layer, expert_id)`.
    #[inline]
    pub const fn new(layer: u16, expert_id: u32) -> Self {
        Self { layer, expert_id }
    }
}

/// Result of calling [`TinyLfuExpertCache::admit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmitResult {
    /// Whether `(layer, expert_id)` is resident in the cache after admission.
    pub admitted: bool,
    /// Key evicted to make room, if any.
    pub evicted: Option<ExpertKey>,
}

/// Compact 4-bit Count-Min Sketch with periodic halving for bounded frequency tracking.
#[derive(Clone, Debug)]
struct CountMinSketch {
    width_mask: usize,
    rows: [Vec<u8>; 4],
    total_increments: usize,
    reset_threshold: usize,
}

impl CountMinSketch {
    const SEEDS: [u64; 4] = [
        0x9e37_79b9_7f4a_7c15,
        0xbf58_476d_1ce4_e5b9,
        0x94d0_49bb_1331_11eb,
        0xd6e8_feb8_6659_fd93,
    ];

    fn new(capacity: usize) -> Self {
        // The sketch is bounded so extreme capacities cannot overflow
        // `next_power_of_two` or demand gigabytes of memory.
        const MAX_SKETCH_WIDTH: usize = 1 << 16;
        let wanted = capacity.saturating_mul(8).max(64);
        let width = wanted
            .checked_next_power_of_two()
            .unwrap_or(MAX_SKETCH_WIDTH)
            .clamp(64, MAX_SKETCH_WIDTH);
        let reset_threshold = width.saturating_mul(4);
        Self {
            width_mask: width - 1,
            rows: [
                vec![0u8; width],
                vec![0u8; width],
                vec![0u8; width],
                vec![0u8; width],
            ],
            total_increments: 0,
            reset_threshold,
        }
    }

    #[inline]
    fn hash_row(key: ExpertKey, seed: u64) -> usize {
        let mut x = ((key.layer as u64) << 32) | (key.expert_id as u64);
        x ^= seed;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) as usize
    }

    fn increment(&mut self, key: ExpertKey) {
        for (row_idx, seed) in Self::SEEDS.iter().enumerate() {
            let col = Self::hash_row(key, *seed) & self.width_mask;
            let cell = &mut self.rows[row_idx][col];
            if *cell < 15 {
                *cell += 1;
            }
        }
        self.total_increments = self.total_increments.saturating_add(1);
        if self.total_increments >= self.reset_threshold {
            self.halve();
        }
    }

    fn estimate(&self, key: ExpertKey) -> u8 {
        let mut min_val = 15u8;
        for (row_idx, seed) in Self::SEEDS.iter().enumerate() {
            let col = Self::hash_row(key, *seed) & self.width_mask;
            let v = self.rows[row_idx][col];
            if v < min_val {
                min_val = v;
            }
        }
        min_val
    }

    fn halve(&mut self) {
        for row in &mut self.rows {
            for cell in row.iter_mut() {
                *cell >>= 1;
            }
        }
        self.total_increments /= 2;
    }
}

/// Fixed-capacity W-TinyLFU expert/organ cache combining a 4-bit Count-Min Sketch
/// with a small admission window and a segmented (probation + protected) recency pool.
///
/// Recency order is stored oldest-at-front, most-recently-used-at-back in each `VecDeque`.
#[derive(Clone, Debug)]
pub struct TinyLfuExpertCache {
    capacity: usize,
    window_cap: usize,
    probation_cap: usize,
    protected_cap: usize,
    window: VecDeque<ExpertKey>,
    probation: VecDeque<ExpertKey>,
    protected: VecDeque<ExpertKey>,
    sketch: CountMinSketch,
    requests: u64,
    hits: u64,
}

impl TinyLfuExpertCache {
    /// Create a W-TinyLFU cache with `capacity` total resident expert slots.
    ///
    /// Allocates ~12.5% of slots (minimum 1 when `capacity >= 8`) to the recency
    /// admission window and ~87.5% to the segmented main cache (80% protected,
    /// 20% probation). For `capacity < 8`, falls back to pure TinyLFU admission
    /// directly into the main pool.
    pub fn new(capacity: usize) -> Self {
        let window_cap = if capacity >= 8 {
            (capacity / 8).max(1)
        } else {
            0
        };
        Self::with_window(capacity, window_cap)
    }

    /// Create a cache with explicit `capacity` and `window_cap` (clamped to `capacity`).
    pub fn with_window(capacity: usize, window_cap: usize) -> Self {
        let window_cap = window_cap.min(capacity);
        let main_cap = capacity - window_cap;
        // Same floor(main_cap * 4 / 5) as before, without overflowing main_cap * 4.
        let protected_cap = (main_cap / 5) * 4 + (main_cap % 5) * 4 / 5;
        let probation_cap = main_cap - protected_cap;
        // Avoid eagerly allocating absurd capacities; the queues grow on demand.
        const MAX_PREALLOC: usize = 1 << 16;
        Self {
            capacity,
            window_cap,
            probation_cap,
            protected_cap,
            window: VecDeque::with_capacity(window_cap.min(MAX_PREALLOC)),
            probation: VecDeque::with_capacity(probation_cap.min(MAX_PREALLOC)),
            protected: VecDeque::with_capacity(protected_cap.min(MAX_PREALLOC)),
            sketch: CountMinSketch::new(capacity),
            requests: 0,
            hits: 0,
        }
    }

    /// Configured maximum resident slots.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current number of resident slots across window, probation, and protected segments.
    #[inline]
    pub fn len(&self) -> usize {
        self.window.len() + self.probation.len() + self.protected.len()
    }

    /// Whether zero slots are currently occupied.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether `(layer, expert_id)` is currently resident without mutating stats.
    pub fn contains(&self, layer: u16, expert_id: u32) -> bool {
        let key = ExpertKey::new(layer, expert_id);
        self.window.contains(&key)
            || self.probation.contains(&key)
            || self.protected.contains(&key)
    }

    /// Total accesses recorded via [`Self::access`].
    #[inline]
    pub fn requests(&self) -> u64 {
        self.requests
    }

    /// Total hits recorded via [`Self::access`].
    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Cumulative hit ratio in `[0.0, 1.0]`. Returns `0.0` if no accesses were recorded.
    #[inline]
    pub fn hit_rate(&self) -> f64 {
        if self.requests == 0 {
            0.0
        } else {
            self.hits as f64 / self.requests as f64
        }
    }

    /// Estimated sketch frequency for `(layer, expert_id)`.
    #[inline]
    pub fn estimated_frequency(&self, layer: u16, expert_id: u32) -> u8 {
        self.sketch.estimate(ExpertKey::new(layer, expert_id))
    }

    /// Record an access to `(layer, expert_id)`.
    ///
    /// Always updates the frequency sketch. On a hit, refreshes recency (promoting
    /// probation entries into protected) and returns `true`; on a miss, returns `false`.
    pub fn access(&mut self, layer: u16, expert_id: u32) -> bool {
        let key = ExpertKey::new(layer, expert_id);
        self.requests += 1;
        self.sketch.increment(key);

        if let Some(pos) = self.window.iter().position(|&k| k == key) {
            self.window.remove(pos);
            self.window.push_back(key);
            self.hits += 1;
            return true;
        }
        if let Some(pos) = self.protected.iter().position(|&k| k == key) {
            self.protected.remove(pos);
            self.protected.push_back(key);
            self.hits += 1;
            return true;
        }
        if let Some(pos) = self.probation.iter().position(|&k| k == key) {
            self.probation.remove(pos);
            self.promote_to_protected(key);
            self.hits += 1;
            return true;
        }
        false
    }

    fn promote_to_protected(&mut self, key: ExpertKey) {
        if self.protected_cap == 0 {
            self.probation.push_back(key);
            return;
        }
        if self.protected.len() >= self.protected_cap {
            if let Some(demoted) = self.protected.pop_front() {
                self.probation.push_back(demoted);
            }
        }
        self.protected.push_back(key);
    }

    fn main_len(&self) -> usize {
        self.probation.len() + self.protected.len()
    }

    fn main_cap(&self) -> usize {
        self.probation_cap + self.protected_cap
    }

    fn main_victim(&self) -> Option<ExpertKey> {
        self.probation
            .front()
            .copied()
            .or_else(|| self.protected.front().copied())
    }

    fn pop_main_victim(&mut self) -> Option<ExpertKey> {
        self.probation
            .pop_front()
            .or_else(|| self.protected.pop_front())
    }

    /// Select the next eviction victim when the cache is at capacity (without mutating state).
    ///
    /// Returns `None` if the cache is not yet full (`len() < capacity()`).
    pub fn select_victim(&self) -> Option<ExpertKey> {
        if self.capacity == 0 || self.len() < self.capacity {
            return None;
        }
        if self.window_cap > 0 && self.window.len() >= self.window_cap {
            let w_victim = self.window.front().copied()?;
            if self.main_cap() > 0 && self.main_len() >= self.main_cap() {
                if let Some(m_victim) = self.main_victim() {
                    if self.sketch.estimate(w_victim) >= self.sketch.estimate(m_victim) {
                        return Some(m_victim);
                    }
                    return Some(w_victim);
                }
            }
            return Some(w_victim);
        }
        self.main_victim().or_else(|| self.window.front().copied())
    }

    /// Admit `(layer, expert_id)` into the cache, applying TinyLFU frequency filtering
    /// against the victim when full.
    pub fn admit(&mut self, layer: u16, expert_id: u32) -> AdmitResult {
        if self.capacity == 0 {
            return AdmitResult {
                admitted: false,
                evicted: None,
            };
        }
        let key = ExpertKey::new(layer, expert_id);

        if let Some(pos) = self.window.iter().position(|&k| k == key) {
            self.window.remove(pos);
            self.window.push_back(key);
            return AdmitResult {
                admitted: true,
                evicted: None,
            };
        }
        if let Some(pos) = self.protected.iter().position(|&k| k == key) {
            self.protected.remove(pos);
            self.protected.push_back(key);
            return AdmitResult {
                admitted: true,
                evicted: None,
            };
        }
        if let Some(pos) = self.probation.iter().position(|&k| k == key) {
            self.probation.remove(pos);
            self.promote_to_protected(key);
            return AdmitResult {
                admitted: true,
                evicted: None,
            };
        }

        // Fast path: cache has free capacity.
        if self.window_cap > 0 {
            if self.window.len() < self.window_cap {
                self.window.push_back(key);
                return AdmitResult {
                    admitted: true,
                    evicted: None,
                };
            }
            // Window is full: spill window LRU candidate to main cache.
            let candidate = self.window.pop_front().expect("window_cap > 0 and full");
            self.window.push_back(key);

            if self.main_cap() == 0 {
                return AdmitResult {
                    admitted: true,
                    evicted: Some(candidate),
                };
            }
            if self.main_len() < self.main_cap() {
                self.probation.push_back(candidate);
                return AdmitResult {
                    admitted: true,
                    evicted: None,
                };
            }
            let Some(m_victim) = self.main_victim() else {
                self.probation.push_back(candidate);
                return AdmitResult {
                    admitted: true,
                    evicted: None,
                };
            };
            if self.sketch.estimate(candidate) >= self.sketch.estimate(m_victim) {
                let evicted = self.pop_main_victim();
                self.probation.push_back(candidate);
                AdmitResult {
                    admitted: true,
                    evicted,
                }
            } else {
                AdmitResult {
                    admitted: true,
                    evicted: Some(candidate),
                }
            }
        } else {
            // Pure TinyLFU mode (window_cap == 0): direct frequency comparison against main victim.
            if self.main_len() < self.main_cap() {
                self.probation.push_back(key);
                return AdmitResult {
                    admitted: true,
                    evicted: None,
                };
            }
            let Some(m_victim) = self.main_victim() else {
                return AdmitResult {
                    admitted: false,
                    evicted: None,
                };
            };
            if self.sketch.estimate(key) >= self.sketch.estimate(m_victim) {
                let evicted = self.pop_main_victim();
                self.probation.push_back(key);
                AdmitResult {
                    admitted: true,
                    evicted,
                }
            } else {
                AdmitResult {
                    admitted: false,
                    evicted: None,
                }
            }
        }
    }
}

/// One token's routing decision for a single layer and expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenExpertRoute {
    pub token_idx: u32,
    pub layer: u16,
    pub expert_id: u32,
    pub weight: f32,
}

/// One token activation index and gating weight assigned to a grouped expert pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenWeight {
    pub token_idx: u32,
    pub weight: f32,
}

/// All tokens in a prefill batch that route to `(layer, expert_id)`.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertPrefillGroup {
    pub layer: u16,
    pub expert_id: u32,
    pub assignments: Vec<TokenWeight>,
}

/// Group token-to-expert routing assignments by `(layer, expert_id)` so each expert
/// weight matrix is fetched once per layer per batch instead of once per token.
///
/// Output is deterministically ordered by `(layer, expert_id)` with each group's
/// `assignments` ordered by `token_idx`.
pub fn schedule_expert_centric_prefill(
    routes: &[TokenExpertRoute],
) -> Vec<ExpertPrefillGroup> {
    if routes.is_empty() {
        return Vec::new();
    }

    let mut sorted: Vec<TokenExpertRoute> = routes.to_vec();
    sorted.sort_unstable_by(|a, b| {
        a.layer
            .cmp(&b.layer)
            .then(a.expert_id.cmp(&b.expert_id))
            .then(a.token_idx.cmp(&b.token_idx))
    });

    let mut groups: Vec<ExpertPrefillGroup> = Vec::new();
    for r in sorted {
        match groups.last_mut() {
            Some(cur) if cur.layer == r.layer && cur.expert_id == r.expert_id => {
                cur.assignments.push(TokenWeight {
                    token_idx: r.token_idx,
                    weight: r.weight,
                });
            }
            _ => {
                groups.push(ExpertPrefillGroup {
                    layer: r.layer,
                    expert_id: r.expert_id,
                    assignments: vec![TokenWeight {
                        token_idx: r.token_idx,
                        weight: r.weight,
                    }],
                });
            }
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }
        fn next_f64(&mut self) -> f64 {
            // 53-bit deterministic uniform in [0, 1).
            ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    fn build_zipf_cdf(n: usize, exponent: f64) -> Vec<f64> {
        // Use integer/rational power approximation only via repeated multiplication or
        // simple Zipf s=1.0..2.0; for exact s=1.2 without libm in no_std, compute
        // weights for s=1.25 via integer powers or x^(-1.0 - 0.25) using sqrt-free?
        // Actually `no_std` cannot call `f64::powf`; use exact s=1.5? Wait: we can use
        // Newton sqrt for s=1.5 (`1 / (r * sqrt(r))`), which is pure arithmetic!
        let mut weights = Vec::with_capacity(n);
        let mut sum = 0.0f64;
        for rank in 1..=n {
            let r = rank as f64;
            let w = if (exponent - 1.0).abs() < 1e-9 {
                1.0 / r
            } else {
                // s = 1.5 via deterministic Newton-Raphson sqrt.
                let mut s = r;
                for _ in 0..16 {
                    s = 0.5 * (s + r / s);
                }
                1.0 / (r * s)
            };
            sum += w;
            weights.push(sum);
        }
        for v in &mut weights {
            *v /= sum;
        }
        weights
    }

    fn sample_zipf(cdf: &[f64], rng: &mut Lcg) -> u32 {
        let u = rng.next_f64();
        let mut lo = 0usize;
        let mut hi = cdf.len() - 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if cdf[mid] < u {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo as u32
    }

    #[test]
    fn tinylfu_exceeds_85_percent_hit_rate_on_zipfian_traffic() {
        let num_experts = 128usize;
        let cache_slots = 32usize;
        let cdf = build_zipf_cdf(num_experts, 1.5);
        let mut rng = Lcg(0x5eed_1234_9999_0001);
        let mut cache = TinyLfuExpertCache::new(cache_slots);

        let total_accesses = 10_000usize;
        for step in 0..total_accesses {
            let expert = sample_zipf(&cdf, &mut rng);
            let layer = (step % 2) as u16;
            if !cache.access(layer, expert) {
                cache.admit(layer, expert);
            }
        }

        let hr = cache.hit_rate();
        assert!(
            hr > 0.85,
            "expected TinyLFU hit rate > 0.85 on Zipfian traffic, got {hr:.4}"
        );
        assert_eq!(cache.len(), cache_slots);
        assert!(cache.select_victim().is_some());
    }

    #[test]
    fn tinylfu_pure_admission_protects_hot_set_from_scan() {
        let mut cache = TinyLfuExpertCache::with_window(4, 0);
        for e in 0..4 {
            for _ in 0..5 {
                assert!(!cache.access(0, e) || cache.contains(0, e));
                cache.admit(0, e);
            }
        }
        assert_eq!(cache.len(), 4);

        // One-hit-wonder scan of cold experts 100..120 must be rejected.
        for cold in 100..120 {
            assert!(!cache.access(0, cold));
            let res = cache.admit(0, cold);
            assert!(!res.admitted);
            assert!(res.evicted.is_none());
        }
        for hot in 0..4 {
            assert!(cache.contains(0, hot));
        }
    }

    #[test]
    fn coalesced_reads_align_to_4k_and_merge_bursts() {
        let requests = [
            ExpertBlockRequest {
                offset_bytes: 9000,
                len_bytes: 1500,
                expert_id: 7,
            },
            ExpertBlockRequest {
                offset_bytes: 100,
                len_bytes: 3000,
                expert_id: 1,
            },
            ExpertBlockRequest {
                offset_bytes: 4200,
                len_bytes: 3900,
                expert_id: 2,
            },
            ExpertBlockRequest {
                offset_bytes: 32768,
                len_bytes: 5000,
                expert_id: 9,
            },
            ExpertBlockRequest {
                offset_bytes: 0,
                len_bytes: 0,
                expert_id: 99,
            },
        ];

        let plan = plan_coalesced_reads(&requests, DEFAULT_MAX_GAP_BYTES);
        assert_eq!(plan.len(), 2);

        // Burst 1: [0..4096] (expert 1), [4096..8192] (expert 2), [8192..12288] (expert 7)
        assert_eq!(plan[0].offset_bytes, 0);
        assert_eq!(plan[0].len_bytes, 12288);
        assert_eq!(plan[0].expert_ids, vec![1, 2, 7]);

        // Burst 2: [32768..40960] (expert 9)
        assert_eq!(plan[1].offset_bytes, 32768);
        assert_eq!(plan[1].len_bytes, 8192);
        assert_eq!(plan[1].expert_ids, vec![9]);

        for read in &plan {
            assert_eq!(read.offset_bytes % PAGE_BYTES, 0);
            assert_eq!(read.len_bytes % PAGE_BYTES, 0);
            assert!(read.len_bytes > 0);
        }
    }

    #[test]
    fn boundary_inputs_stay_aligned_and_do_not_panic() {
        assert_eq!(align_up_4k(u64::MAX) % PAGE_BYTES, 0);

        let requests = [
            ExpertBlockRequest { offset_bytes: 4096, len_bytes: 10, expert_id: 1 },
            ExpertBlockRequest { offset_bytes: u64::MAX - 100, len_bytes: 500, expert_id: 2 },
            ExpertBlockRequest { offset_bytes: !(PAGE_BYTES - 1), len_bytes: 1, expert_id: 3 },
        ];
        let plan = plan_coalesced_reads(&requests, DEFAULT_MAX_GAP_BYTES);
        assert!(!plan.is_empty());
        for read in &plan {
            assert_eq!(read.offset_bytes % PAGE_BYTES, 0);
            assert_eq!(read.len_bytes % PAGE_BYTES, 0);
            assert!(read.len_bytes > 0);
        }

        let huge = TinyLfuExpertCache::new(usize::MAX);
        assert_eq!(huge.capacity(), usize::MAX);
        let huge_window = TinyLfuExpertCache::with_window(usize::MAX, usize::MAX);
        assert_eq!(huge_window.capacity(), usize::MAX);
    }

    #[test]
    fn expert_centric_prefill_deduplicates_per_layer_per_batch() {
        let mut routes = Vec::new();
        // 16 tokens, 2 layers, top-2 over 4 experts -> 64 token-expert assignments
        // collapse to at most 8 unique (layer, expert_id) groups.
        for token in 0..16u32 {
            for layer in 0..2u16 {
                let e0 = (token + layer as u32) % 4;
                let e1 = (token + layer as u32 + 1) % 4;
                routes.push(TokenExpertRoute {
                    token_idx: token,
                    layer,
                    expert_id: e0,
                    weight: 0.6,
                });
                routes.push(TokenExpertRoute {
                    token_idx: token,
                    layer,
                    expert_id: e1,
                    weight: 0.4,
                });
            }
        }

        let groups = schedule_expert_centric_prefill(&routes);
        assert_eq!(groups.len(), 8);
        let total_assignments: usize = groups.iter().map(|g| g.assignments.len()).sum();
        assert_eq!(total_assignments, routes.len());

        // Verify deterministic ordering and uniqueness of (layer, expert_id).
        for win in groups.windows(2) {
            assert!((win[0].layer, win[0].expert_id) < (win[1].layer, win[1].expert_id));
        }
        for g in &groups {
            assert_eq!(g.assignments.len(), 8);
        }
    }
}

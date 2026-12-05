// SPDX-License-Identifier: Apache-2.0
//! numpy's legacy `RandomState` (MT19937), just enough to reproduce
//! `np.random.seed(s); np.random.permutation(n)` and `RandomState(s).permutation(n)`
//! bit for bit, so batches here are batches in Python and teacher dumps are interchangeable.

pub struct Mt19937 {
    mt: [u32; 624],
    idx: usize,
}

impl Mt19937 {
    /// `mt19937_seed`: what numpy does for an integer seed.
    pub fn new(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1812433253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { mt, idx: 624 }
    }

    fn twist(&mut self) {
        for i in 0..624 {
            let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
            let mut v = self.mt[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 {
                v ^= 0x9908_b0df;
            }
            self.mt[i] = v;
        }
        self.idx = 0;
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            self.twist();
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// numpy `random_interval(max)`: uniform in `0..=max` by masked rejection.
    fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        for s in [1, 2, 4, 8, 16, 32] {
            mask |= mask >> s;
        }
        if max <= 0xffff_ffff {
            loop {
                let v = (self.next_u32() as u64) & mask;
                if v <= max {
                    return v;
                }
            }
        }
        loop {
            let v = (((self.next_u32() as u64) << 32) | self.next_u32() as u64) & mask;
            if v <= max {
                return v;
            }
        }
    }

    /// `RandomState.permutation(n)` (legacy Fisher-Yates over `arange(n)`).
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut a: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.interval(i as u64) as usize;
            a.swap(i, j);
        }
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values from numpy 2.x: `np.random.RandomState(123).permutation(10)`.
    #[test]
    fn matches_numpy() {
        assert_eq!(Mt19937::new(123).permutation(10), vec![4, 0, 7, 5, 8, 3, 1, 6, 9, 2]);
        assert_eq!(Mt19937::new(0).permutation(7), vec![6, 2, 1, 3, 0, 5, 4]);
        assert_eq!(Mt19937::new(123).permutation(1000)[..10], [131, 203, 50, 585, 138, 632, 328, 461, 924, 479]);
    }
}

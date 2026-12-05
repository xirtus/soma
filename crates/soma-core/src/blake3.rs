// SPDX-License-Identifier: Apache-2.0
//! BLAKE3-256, written out from the specification (portable, one thread).

const IV: [u32; 8] = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19];
const PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const CHUNK_START: u32 = 1;
const CHUNK_END: u32 = 2;
const PARENT: u32 = 4;
const ROOT: u32 = 8;
const CHUNK: usize = 1024;

#[inline(always)]
fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, x: u32, y: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(x);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(y);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

fn compress(cv: &[u32; 8], block: &[u32; 16], counter: u64, len: u32, flags: u32) -> [u32; 16] {
    let mut s = [cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7], IV[0], IV[1], IV[2], IV[3], counter as u32, (counter >> 32) as u32, len, flags];
    let mut m = *block;
    for round in 0..7 {
        g(&mut s, 0, 4, 8, 12, m[0], m[1]);
        g(&mut s, 1, 5, 9, 13, m[2], m[3]);
        g(&mut s, 2, 6, 10, 14, m[4], m[5]);
        g(&mut s, 3, 7, 11, 15, m[6], m[7]);
        g(&mut s, 0, 5, 10, 15, m[8], m[9]);
        g(&mut s, 1, 6, 11, 12, m[10], m[11]);
        g(&mut s, 2, 7, 8, 13, m[12], m[13]);
        g(&mut s, 3, 4, 9, 14, m[14], m[15]);
        if round < 6 {
            let old = m;
            for i in 0..16 {
                m[i] = old[PERM[i]];
            }
        }
    }
    for i in 0..8 {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
    }
    s
}

fn words(block: &[u8; 64]) -> [u32; 16] {
    let mut w = [0u32; 16];
    for (i, c) in block.chunks_exact(4).enumerate() {
        w[i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    w
}

fn first8(s: [u32; 16]) -> [u32; 8] {
    [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]
}

/// What a node hands to its parent, or the root its digest.
struct Output {
    cv: [u32; 8],
    block: [u32; 16],
    counter: u64,
    len: u32,
    flags: u32,
}

impl Output {
    fn chaining(&self) -> [u32; 8] {
        first8(compress(&self.cv, &self.block, self.counter, self.len, self.flags))
    }
    fn root(&self) -> [u8; 32] {
        let s = compress(&self.cv, &self.block, 0, self.len, self.flags | ROOT);
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..i * 4 + 4].copy_from_slice(&s[i].to_le_bytes());
        }
        out
    }
}

fn parent(left: &[u32; 8], right: &[u32; 8]) -> Output {
    let mut block = [0u32; 16];
    block[..8].copy_from_slice(left);
    block[8..].copy_from_slice(right);
    Output { cv: IV, block, counter: 0, len: 64, flags: PARENT }
}

struct ChunkState {
    cv: [u32; 8],
    counter: u64,
    block: [u8; 64],
    block_len: usize,
    blocks: usize,
}

impl ChunkState {
    fn new(counter: u64) -> ChunkState {
        ChunkState { cv: IV, counter, block: [0; 64], block_len: 0, blocks: 0 }
    }
    fn len(&self) -> usize {
        self.blocks * 64 + self.block_len
    }
    fn start(&self) -> u32 {
        if self.blocks == 0 { CHUNK_START } else { 0 }
    }
    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            // A full block is compressed only once more input shows it is not the last.
            if self.block_len == 64 {
                self.cv = first8(compress(&self.cv, &words(&self.block), self.counter, 64, self.start()));
                self.blocks += 1;
                self.block = [0; 64];
                self.block_len = 0;
            }
            let take = (64 - self.block_len).min(input.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&input[..take]);
            self.block_len += take;
            input = &input[take..];
        }
    }
    fn output(&self) -> Output {
        Output { cv: self.cv, block: words(&self.block), counter: self.counter, len: self.block_len as u32, flags: self.start() | CHUNK_END }
    }
}

/// An incremental BLAKE3 hash.
pub struct Hasher {
    chunk: ChunkState,
    /// Chaining values of finished subtrees, largest first.
    stack: [[u32; 8]; 54],
    depth: usize,
}

impl Default for Hasher {
    fn default() -> Hasher {
        Hasher::new()
    }
}

impl Hasher {
    pub fn new() -> Hasher {
        Hasher { chunk: ChunkState::new(0), stack: [[0; 8]; 54], depth: 0 }
    }

    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk.len() == CHUNK {
                let mut cv = self.chunk.output().chaining();
                let mut total = self.chunk.counter + 1;
                // Merge every finished pair of equal subtrees.
                while total & 1 == 0 {
                    self.depth -= 1;
                    cv = parent(&self.stack[self.depth], &cv).chaining();
                    total >>= 1;
                }
                self.stack[self.depth] = cv;
                self.depth += 1;
                self.chunk = ChunkState::new(self.chunk.counter + 1);
            }
            let take = (CHUNK - self.chunk.len()).min(input.len());
            self.chunk.update(&input[..take]);
            input = &input[take..];
        }
    }

    pub fn finalize(&self) -> [u8; 32] {
        let mut out = self.chunk.output();
        for i in (0..self.depth).rev() {
            out = parent(&self.stack[i], &out.chaining());
        }
        out.root()
    }
}

/// The 32-byte digest of `data`.
pub fn hash(data: &[u8]) -> [u8; 32] {
    let mut h = Hasher::new();
    h.update(data);
    h.finalize()
}

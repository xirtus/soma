// SPDX-License-Identifier: Apache-2.0
//! Ed25519 signatures on contract documents (CONTRACT.md, "Hashing and
//! signing"), with SHA-512 and the curve written from RFC 6234 and RFC 8032 so
//! the crate keeps no dependencies.
//!
//! A signature is over `"soma-sig-v0.1:" + <schema string> + ":" + <the 32 raw
//! bytes of the document's content hash>` and sits in the document's top-level
//! `signature` table, which the content hash leaves out.
//!
//! Checking a signature handles public data only. Signing handles the private
//! key: the scalar arithmetic here has no branches or table lookups that depend
//! on it, but the code has not been audited, so sign on a machine you trust.
//! Tested against the RFC 8032 vectors and against what the Python
//! `soma-contract` package (OpenSSL underneath) signs, accepts and refuses
//! (tests/data/sig_cases.json).

use crate::bundle::content_hash;
use crate::value::Value;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

// ------------------------------------------------------------------ SHA-512

const K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc, 0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2, 0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65, 0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4, 0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df, 0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30, 0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8, 0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec, 0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178, 0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c, 0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

fn compress(h: &mut [u64; 8], block: &[u8]) {
    let mut w = [0u64; 80];
    for (i, c) in block.chunks_exact(8).enumerate() {
        w[i] = u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
    }
    for i in 16..80 {
        let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
        let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let mut v = *h;
    for i in 0..80 {
        let s1 = v[4].rotate_right(14) ^ v[4].rotate_right(18) ^ v[4].rotate_right(41);
        let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
        let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
        let s0 = v[0].rotate_right(28) ^ v[0].rotate_right(34) ^ v[0].rotate_right(39);
        let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
        let t2 = s0.wrapping_add(maj);
        v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
    }
    for i in 0..8 {
        h[i] = h[i].wrapping_add(v[i]);
    }
}

/// SHA-512 of the parts, one after another.
pub fn sha512(parts: &[&[u8]]) -> [u8; 64] {
    let mut h: [u64; 8] = [0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1, 0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179];
    let (mut buf, mut n, mut total) = ([0u8; 128], 0usize, 0u128);
    for part in parts {
        total += part.len() as u128;
        for &b in *part {
            buf[n] = b;
            n += 1;
            if n == 128 {
                compress(&mut h, &buf);
                n = 0;
            }
        }
    }
    buf[n] = 0x80;
    n += 1;
    if n > 112 {
        buf[n..].fill(0);
        compress(&mut h, &buf);
        n = 0;
    }
    buf[n..112].fill(0);
    buf[112..].copy_from_slice(&(total * 8).to_be_bytes());
    compress(&mut h, &buf);
    let mut out = [0u8; 64];
    for (i, x) in h.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&x.to_be_bytes());
    }
    out
}

// ------------------------------------------------- the field, mod 2^255 - 19

/// Five limbs of 51 bits, little end first.
type Fe = [u64; 5];
const M51: u64 = (1 << 51) - 1;
const ZERO: Fe = [0; 5];
const ONE: Fe = [1, 0, 0, 0, 0];

fn carry(mut f: Fe) -> Fe {
    for i in 0..4 {
        f[i + 1] += f[i] >> 51;
        f[i] &= M51;
    }
    f[0] += 19 * (f[4] >> 51);
    f[4] &= M51;
    f
}

fn add(a: &Fe, b: &Fe) -> Fe {
    carry([a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4]])
}

fn sub(a: &Fe, b: &Fe) -> Fe {
    // a + 4p - b: every limb of 4p is above any limb `carry` leaves.
    carry([a[0] + 0x1f_ffff_ffff_ffb4 - b[0], a[1] + 0x1f_ffff_ffff_fffc - b[1], a[2] + 0x1f_ffff_ffff_fffc - b[2], a[3] + 0x1f_ffff_ffff_fffc - b[3], a[4] + 0x1f_ffff_ffff_fffc - b[4]])
}

fn mul(a: &Fe, b: &Fe) -> Fe {
    let m = |x: u64, y: u64| x as u128 * y as u128;
    let (b1, b2, b3, b4) = (b[1] * 19, b[2] * 19, b[3] * 19, b[4] * 19);
    let mut r = [
        m(a[0], b[0]) + m(a[1], b4) + m(a[2], b3) + m(a[3], b2) + m(a[4], b1),
        m(a[0], b[1]) + m(a[1], b[0]) + m(a[2], b4) + m(a[3], b3) + m(a[4], b2),
        m(a[0], b[2]) + m(a[1], b[1]) + m(a[2], b[0]) + m(a[3], b4) + m(a[4], b3),
        m(a[0], b[3]) + m(a[1], b[2]) + m(a[2], b[1]) + m(a[3], b[0]) + m(a[4], b4),
        m(a[0], b[4]) + m(a[1], b[3]) + m(a[2], b[2]) + m(a[3], b[1]) + m(a[4], b[0]),
    ];
    for i in 0..4 {
        r[i + 1] += r[i] >> 51;
        r[i] &= M51 as u128;
    }
    let t = (r[0] & M51 as u128) + 19 * (r[4] >> 51);
    r[4] &= M51 as u128;
    carry([t as u64 & M51, r[1] as u64 + (t >> 51) as u64, r[2] as u64, r[3] as u64, r[4] as u64])
}

fn sq(a: &Fe) -> Fe {
    mul(a, a)
}

/// `a` to a public power given as 32 bytes, little end first.
fn pow(a: &Fe, e: &[u8; 32]) -> Fe {
    let mut r = ONE;
    for i in (0..255).rev() {
        r = sq(&r);
        if (e[i / 8] >> (i % 8)) & 1 == 1 {
            r = mul(&r, a);
        }
    }
    r
}

const fn exponent(low: u8, high: u8) -> [u8; 32] {
    let mut e = [0xff; 32];
    e[0] = low;
    e[31] = high;
    e
}
/// p - 2.
const INVERT: [u8; 32] = exponent(0xeb, 0x7f);
/// (p - 5) / 8.
const ROOT: [u8; 32] = exponent(0xfd, 0x0f);
/// (p - 1) / 4.
const QUARTER: [u8; 32] = exponent(0xfb, 0x1f);

fn invert(a: &Fe) -> Fe {
    pow(a, &INVERT)
}

fn fe_bytes(f: &Fe) -> [u8; 32] {
    let mut f = carry(carry(*f));
    // q is 1 exactly when f >= p.
    let mut q = (f[0] + 19) >> 51;
    for limb in &f[1..] {
        q = (limb + q) >> 51;
    }
    f[0] += 19 * q;
    for i in 0..4 {
        f[i + 1] += f[i] >> 51;
        f[i] &= M51;
    }
    f[4] &= M51;
    let mut out = [0u8; 32];
    let (mut acc, mut bits, mut o) = (0u128, 0, 0);
    for limb in f {
        acc |= (limb as u128) << bits;
        bits += 51;
        while bits >= 8 && o < 32 {
            out[o] = acc as u8;
            acc >>= 8;
            bits -= 8;
            o += 1;
        }
    }
    if o < 32 {
        out[o] = acc as u8;
    }
    out
}

/// The low 255 bits of 32 bytes as a field element (a value of p or more wraps).
fn fe_from(b: &[u8; 32]) -> Fe {
    let w = |i: usize| u64::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3], b[i + 4], b[i + 5], b[i + 6], b[i + 7]]);
    [w(0) & M51, (w(6) >> 3) & M51, (w(12) >> 6) & M51, (w(19) >> 1) & M51, (w(24) >> 12) & M51]
}

fn fe_small(n: u64) -> Fe {
    [n, 0, 0, 0, 0]
}

fn fe_eq(a: &Fe, b: &Fe) -> bool {
    fe_bytes(a) == fe_bytes(b)
}

/// `b` where `mask` is all ones, `a` where it is zero.
fn fe_select(a: &Fe, b: &Fe, mask: u64) -> Fe {
    let mut r = *a;
    for i in 0..5 {
        r[i] ^= mask & (a[i] ^ b[i]);
    }
    r
}

// ------------------------------------------------------------------ the curve

/// A point in extended coordinates: x = X/Z, y = Y/Z, T = XY/Z.
#[derive(Clone, Copy)]
struct Point {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

const IDENTITY: Point = Point { x: ZERO, y: ONE, z: ONE, t: ZERO };

/// The curve's d = -121665/121666.
fn d() -> Fe {
    mul(&sub(&ZERO, &fe_small(121665)), &invert(&fe_small(121666)))
}

struct Curve {
    d2: Fe,
    base: Point,
}

impl Curve {
    fn new() -> Curve {
        let d = d();
        // The base point is the one with y = 4/5 and even x.
        let mut b = [0x66u8; 32];
        b[0] = 0x58;
        let base = decompress(&b, &d).unwrap_or(IDENTITY);
        Curve { d2: add(&d, &d), base }
    }

    /// The complete addition law: right for every pair of points, doubling included.
    fn add(&self, p: &Point, q: &Point) -> Point {
        let a = mul(&sub(&p.y, &p.x), &sub(&q.y, &q.x));
        let b = mul(&add(&p.y, &p.x), &add(&q.y, &q.x));
        let c = mul(&mul(&p.t, &self.d2), &q.t);
        let zz = mul(&p.z, &q.z);
        let d = add(&zz, &zz);
        let (e, f, g, h) = (sub(&b, &a), sub(&d, &c), add(&d, &c), add(&b, &a));
        Point { x: mul(&e, &f), y: mul(&g, &h), z: mul(&f, &g), t: mul(&e, &h) }
    }

    /// `k` times `p`, `k` as 32 bytes little end first. The same work whatever `k` is.
    fn mul(&self, k: &[u8; 32], p: &Point) -> Point {
        let mut q = IDENTITY;
        for i in (0..256).rev() {
            q = self.add(&q, &q);
            let with = self.add(&q, p);
            let mask = 0u64.wrapping_sub(((k[i / 8] >> (i % 8)) & 1) as u64);
            q = Point { x: fe_select(&q.x, &with.x, mask), y: fe_select(&q.y, &with.y, mask), z: fe_select(&q.z, &with.z, mask), t: fe_select(&q.t, &with.t, mask) };
        }
        q
    }
}

fn compress_point(p: &Point) -> [u8; 32] {
    let zi = invert(&p.z);
    let mut out = fe_bytes(&mul(&p.y, &zi));
    out[31] |= (fe_bytes(&mul(&p.x, &zi))[0] & 1) << 7;
    out
}

/// The point 32 bytes name, or `None` when there is no such point on the curve.
/// A y of p or more is taken modulo p, as OpenSSL does.
fn decompress(b: &[u8; 32], d: &Fe) -> Option<Point> {
    let y = fe_from(b);
    let yy = sq(&y);
    let (u, v) = (sub(&yy, &ONE), add(&mul(d, &yy), &ONE));
    // x = u v^3 (u v^7)^((p-5)/8), then fix it up by sqrt(-1) if needed.
    let v3 = mul(&sq(&v), &v);
    let mut x = mul(&mul(&u, &v3), &pow(&mul(&u, &mul(&sq(&v3), &v)), &ROOT));
    let vxx = mul(&v, &sq(&x));
    if !fe_eq(&vxx, &u) {
        if !fe_eq(&vxx, &sub(&ZERO, &u)) {
            return None;
        }
        x = mul(&x, &pow(&fe_small(2), &QUARTER));
    }
    if (fe_bytes(&x)[0] & 1) != (b[31] >> 7) {
        x = sub(&ZERO, &x);
    }
    Some(Point { x, y, z: ONE, t: mul(&x, &y) })
}

// ------------------------------------------- scalars, mod the group's order L

const L: [u64; 4] = [0x5812631a5cf5d3ed, 0x14def9dea2f79cd6, 0, 0x1000000000000000];

/// `a - L` and whether that borrowed (a < L).
fn sub_l(a: &[u64; 4]) -> ([u64; 4], u64) {
    let (mut out, mut borrow) = ([0u64; 4], 0u64);
    for i in 0..4 {
        let (x, b1) = a[i].overflowing_sub(L[i]);
        let (x, b2) = x.overflowing_sub(borrow);
        out[i] = x;
        borrow = (b1 | b2) as u64;
    }
    (out, borrow)
}

/// A number of up to 512 bits (limbs little end first) modulo L, one bit at a
/// time, with no branch on the number.
fn reduce(n: &[u64; 8]) -> [u64; 4] {
    let mut r = [0u64; 4];
    for i in (0..512).rev() {
        let bit = (n[i / 64] >> (i % 64)) & 1;
        r = [(r[0] << 1) | bit, (r[1] << 1) | (r[0] >> 63), (r[2] << 1) | (r[1] >> 63), (r[3] << 1) | (r[2] >> 63)];
        let (less, borrow) = sub_l(&r);
        let keep = 0u64.wrapping_sub(borrow);
        for j in 0..4 {
            r[j] = (r[j] & keep) | (less[j] & !keep);
        }
    }
    r
}

fn limbs<const N: usize>(b: &[u8]) -> [u64; N] {
    let mut out = [0u64; N];
    for (i, c) in b.chunks(8).enumerate().take(N) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        out[i] = u64::from_le_bytes(w);
    }
    out
}

fn scalar_bytes(s: &[u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, x) in s.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&x.to_le_bytes());
    }
    out
}

/// A 64-byte hash as a scalar.
fn scalar_from_hash(h: &[u8; 64]) -> [u64; 4] {
    reduce(&limbs::<8>(h))
}

/// `(a * b + c) mod L`.
fn mul_add(a: &[u64; 4], b: &[u64; 4], c: &[u64; 4]) -> [u64; 4] {
    let mut wide = [0u64; 8];
    for i in 0..4 {
        let mut carry = 0u128;
        for j in 0..4 {
            let t = a[i] as u128 * b[j] as u128 + wide[i + j] as u128 + carry;
            wide[i + j] = t as u64;
            carry = t >> 64;
        }
        wide[i + 4] = carry as u64;
    }
    let mut carry = 0u128;
    for (i, w) in wide.iter_mut().enumerate() {
        let t = *w as u128 + if i < 4 { c[i] as u128 } else { 0 } + carry;
        *w = t as u64;
        carry = t >> 64;
    }
    reduce(&wide)
}

// ---------------------------------------------------------------- signatures

/// The private scalar and the nonce prefix a 32-byte private key expands to.
fn expand(private_key: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
    let h = sha512(&[private_key]);
    let (mut a, mut prefix) = ([0u8; 32], [0u8; 32]);
    a.copy_from_slice(&h[..32]);
    prefix.copy_from_slice(&h[32..]);
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;
    (a, prefix)
}

/// The public key of a 32-byte private key.
pub fn public_key(private_key: &[u8; 32]) -> [u8; 32] {
    let c = Curve::new();
    compress_point(&c.mul(&expand(private_key).0, &c.base))
}

/// Signs `message` (RFC 8032, pure Ed25519). The same key and message always
/// give the same 64 bytes.
pub fn sign(private_key: &[u8; 32], message: &[u8]) -> [u8; 64] {
    let c = Curve::new();
    let (a, prefix) = expand(private_key);
    let public = compress_point(&c.mul(&a, &c.base));
    let r = scalar_from_hash(&sha512(&[&prefix, message]));
    let big_r = compress_point(&c.mul(&scalar_bytes(&r), &c.base));
    let k = scalar_from_hash(&sha512(&[&big_r, &public, message]));
    let s = mul_add(&k, &limbs::<4>(&a), &r);
    let mut out = [0u8; 64];
    out[..32].copy_from_slice(&big_r);
    out[32..].copy_from_slice(&scalar_bytes(&s));
    out
}

/// Whether `signature` is `public_key`'s signature of `message`: S must be
/// below the group order, the key must name a point, and `[S]B - [k]A` must
/// encode to exactly R.
pub fn verify(public_key: &[u8; 32], message: &[u8], signature: &[u8; 64]) -> bool {
    let (mut r, mut s) = ([0u8; 32], [0u8; 32]);
    r.copy_from_slice(&signature[..32]);
    s.copy_from_slice(&signature[32..]);
    if sub_l(&limbs::<4>(&s)).1 == 0 {
        return false;
    }
    let c = Curve::new();
    let Some(a) = decompress(public_key, &d()) else { return false };
    let minus_a = Point { x: sub(&ZERO, &a.x), y: a.y, z: a.z, t: sub(&ZERO, &a.t) };
    let k = scalar_bytes(&scalar_from_hash(&sha512(&[&r, public_key, message])));
    compress_point(&c.add(&c.mul(&s, &c.base), &c.mul(&k, &minus_a))) == r
}

// ------------------------------------------------------- contract documents

const DOMAIN: &[u8] = b"soma-sig-v0.1:";

/// Lowercase hex.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Exactly `N` bytes from hex digits of either case.
pub fn unhex<const N: usize>(s: &str) -> Option<[u8; N]> {
    let b = s.as_bytes();
    if b.len() != N * 2 {
        return None;
    }
    let digit = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = digit(b[i * 2])? << 4 | digit(b[i * 2 + 1])?;
    }
    Some(out)
}

/// The bytes a document's signature is over.
pub fn message(doc: &Value) -> Result<Vec<u8>, String> {
    let schema = doc.get("schema").and_then(|s| s.str()).ok_or("no schema field")?;
    let hash = content_hash(doc)?;
    let digest: [u8; 32] = unhex(&hash[7..]).ok_or("content hash")?;
    let mut m = Vec::from(DOMAIN);
    m.extend_from_slice(schema.as_bytes());
    m.push(b':');
    m.extend_from_slice(&digest);
    Ok(m)
}

/// A copy of `doc` signed with a private key given as 64 hex digits; any
/// signature it had is replaced.
pub fn sign_doc(doc: &Value, private_key_hex: &str) -> Result<Value, String> {
    let key: [u8; 32] = unhex(private_key_hex).ok_or("a private key is 64 hex digits")?;
    let Value::Obj(o) = doc else { return Err("a document is a table".into()) };
    let mut out: Vec<(String, Value)> = o.iter().filter(|(k, _)| k != "signature").cloned().collect();
    let unsigned = Value::Obj(out.clone());
    let value = sign(&key, &message(&unsigned)?);
    out.push((
        "signature".into(),
        Value::Obj(alloc::vec![
            ("alg".to_string(), Value::Str("ed25519".into())),
            ("public_key".into(), Value::Str(format!("ed25519:{}", hex(&public_key(&key))))),
            ("value".into(), Value::Str(hex(&value))),
        ]),
    ));
    Ok(Value::Obj(out))
}

/// Checks a document's signature and returns the signer (`ed25519:<hex>`).
/// With `trusted`, the signer must be one of those keys. A signature says who
/// vouches for a document, not that what it says is true.
pub fn verify_doc(doc: &Value, trusted: Option<&[&str]>) -> Result<String, String> {
    let sig = match doc.get("signature") {
        Some(Value::Obj(o)) if !o.is_empty() => doc.get("signature"),
        _ => None,
    }
    .ok_or("document is not signed")?;
    let signer = sig.get("public_key").and_then(|v| v.str()).ok_or("bad signature")?;
    if trusted.is_some_and(|t| !t.contains(&signer)) {
        return Err(format!("signer {signer} is not trusted"));
    }
    let ok = (|| {
        if sig.get("alg").and_then(|v| v.str()) != Some("ed25519") {
            return None;
        }
        let key: [u8; 32] = unhex(signer.strip_prefix("ed25519:")?)?;
        let value: [u8; 64] = unhex(sig.get("value")?.str()?)?;
        Some(verify(&key, &message(doc).ok()?, &value))
    })();
    if ok == Some(true) { Ok(signer.into()) } else { Err("bad signature".into()) }
}

Compute the Adler-32 checksum of `data`: A starts at 1 and B at 0; for each byte, A = (A + byte) mod 65521 and then B = (B + A) mod 65521. The result is B * 65536 + A.

Implement `adler32` in `src/lib.rs`. Keep its signature.

```rust
pub fn adler32(data: &[u8]) -> u32
```

Examples:

- `adler32(b"Wikipedia") == 0x11E60398`
- `adler32(&[]) == 1`

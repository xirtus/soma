Return the number of bit positions in which `a` and `b` differ, or `None` if they have different lengths.

Implement `hamming` in `src/lib.rs`. Keep its signature.

```rust
pub fn hamming(a: &[u8], b: &[u8]) -> Option<u32>
```

Examples:

- `hamming(&[0xff], &[0x0f]) == Some(4)`
- `hamming(&[], &[]) == Some(0)`
- `hamming(&[1], &[1, 2]) == None`

Reverse the order of the lowest `n` bits of `x` (0 to 32) and return them; every higher bit of the result is 0. For `n == 0` return 0.

Implement `reverse_low_bits` in `src/lib.rs`. Keep its signature.

```rust
pub fn reverse_low_bits(x: u32, n: u32) -> u32
```

Examples:

- `reverse_low_bits(0b1101, 4) == 0b1011`
- `reverse_low_bits(0b1101, 3) == 0b101`
- `reverse_low_bits(1, 32) == 1 << 31`

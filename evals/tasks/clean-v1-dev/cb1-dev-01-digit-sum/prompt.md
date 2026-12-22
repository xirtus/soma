Return the sum of the digits of `n` written in base `base` (2 to 36). The digits of 0 sum to 0.

Implement `digit_sum` in `src/lib.rs`. Keep its signature.

```rust
pub fn digit_sum(n: u64, base: u32) -> u32
```

Examples:

- `digit_sum(255, 16) == 30`
- `digit_sum(10, 2) == 2`
- `digit_sum(0, 10) == 0`

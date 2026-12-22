Return the greatest common divisor of all values in `xs`. The GCD of an empty list is 0, and gcd(0, x) = x.

Implement `gcd_all` in `src/lib.rs`. Keep its signature.

```rust
pub fn gcd_all(xs: &[u64]) -> u64
```

Examples:

- `gcd_all(&[12, 18, 30]) == 6`
- `gcd_all(&[]) == 0`
- `gcd_all(&[0, 7]) == 7`

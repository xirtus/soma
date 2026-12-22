Return the arithmetic mean of `xs` rounded down (toward negative infinity), or `None` for an empty slice. The values can be as large as `i64` allows, so the sum may not fit in an `i64`; the mean always does.

Implement `floor_mean` in `src/lib.rs`. Keep its signature.

```rust
pub fn floor_mean(xs: &[i64]) -> Option<i64>
```

Examples:

- `floor_mean(&[1, 2]) == Some(1)`
- `floor_mean(&[-1, -2]) == Some(-2)`
- `floor_mean(&[]) == None`

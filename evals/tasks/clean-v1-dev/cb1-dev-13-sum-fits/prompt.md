Return the exact sum of `xs` if it fits in an `i32`, else `None`. Partial sums along the way may go out of range; only the final total matters. The sum of an empty slice is 0.

Implement `sum_fits` in `src/lib.rs`. Keep its signature.

```rust
pub fn sum_fits(xs: &[i32]) -> Option<i32>
```

Examples:

- `sum_fits(&[1, 2, 3]) == Some(6)`
- `sum_fits(&[i32::MAX, 1]) == None`
- `sum_fits(&[i32::MAX, 1, -1]) == Some(i32::MAX)`

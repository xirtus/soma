Return the largest sum of a non-empty contiguous run of `xs`, or `None` if `xs` is empty. Sums can exceed the `i32` range.

Implement `max_subarray` in `src/lib.rs`. Keep its signature.

```rust
pub fn max_subarray(xs: &[i32]) -> Option<i64>
```

Examples:

- `max_subarray(&[-2, 1, -3, 4, -1, 2, 1, -5, 4]) == Some(6)`
- `max_subarray(&[-3, -1, -2]) == Some(-1)`

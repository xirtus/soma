Return the maximum of every window of `k` consecutive elements of `xs`, from left to right. If `k` is 0 or larger than the length, return an empty vector.

Implement `window_max` in `src/lib.rs`. Keep its signature.

```rust
pub fn window_max(xs: &[i32], k: usize) -> Vec<i32>
```

Examples:

- `window_max(&[1, 3, -1, -3, 5, 3, 6, 7], 3) == vec![3, 3, 5, 5, 6, 7]`
- `window_max(&[1, 2], 3) == vec![]`

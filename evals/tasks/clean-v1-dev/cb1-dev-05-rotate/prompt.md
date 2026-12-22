Return a copy of `xs` rotated left by `k` positions: the element at index `k % len` comes first. `k` may be larger than the length. An empty input gives an empty output.

Implement `rotate_left` in `src/lib.rs`. Keep its signature.

```rust
pub fn rotate_left(xs: &[i32], k: usize) -> Vec<i32>
```

Examples:

- `rotate_left(&[1, 2, 3, 4], 1) == vec![2, 3, 4, 1]`
- `rotate_left(&[1, 2, 3], 5) == vec![3, 1, 2]`

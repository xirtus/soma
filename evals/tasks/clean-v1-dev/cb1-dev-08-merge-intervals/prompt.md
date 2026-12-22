Each `(start, end)` is a closed interval with `start <= end`. Merge every pair of intervals that share at least one point, and return the result sorted by start. Intervals that only touch end-to-end with a gap of one, like (1, 2) and (3, 4), stay separate.

Implement `merge` in `src/lib.rs`. Keep its signature.

```rust
pub fn merge(v: &[(i32, i32)]) -> Vec<(i32, i32)>
```

Examples:

- `merge(&[(5, 6), (1, 3), (2, 4)]) == vec![(1, 4), (5, 6)]`
- `merge(&[(1, 2), (3, 4)]) == vec![(1, 2), (3, 4)]`
- `merge(&[(1, 10), (2, 3)]) == vec![(1, 10)]`

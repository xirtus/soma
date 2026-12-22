`m` is rectangular: every row has the same length. Return its transpose. If `m` has no rows, or its rows are empty, return an empty vector.

Implement `transpose` in `src/lib.rs`. Keep its signature.

```rust
pub fn transpose(m: &[Vec<i32>]) -> Vec<Vec<i32>>
```

Examples:

- `transpose(&[vec![1, 2, 3], vec![4, 5, 6]]) == vec![vec![1, 4], vec![2, 5], vec![3, 6]]`
- `transpose(&[vec![], vec![]]) == vec![]`

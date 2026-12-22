`m` is rectangular. Return its elements in clockwise spiral order starting at the top-left corner: along the top row, down the right column, back along the bottom row, up the left column, then the same for the inner rectangle, and so on.

Implement `spiral` in `src/lib.rs`. Keep its signature.

```rust
pub fn spiral(m: &[Vec<i32>]) -> Vec<i32>
```

Examples:

- `spiral(&[vec![1, 2, 3], vec![4, 5, 6], vec![7, 8, 9]]) == vec![1, 2, 3, 6, 9, 8, 7, 4, 5]`
- `spiral(&[vec![1, 2], vec![3, 4], vec![5, 6]]) == vec![1, 2, 4, 6, 5, 3]`

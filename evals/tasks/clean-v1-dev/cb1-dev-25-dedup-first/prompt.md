Return the values of `xs` with every repeat removed, keeping the first occurrence of each value and the original order.

Implement `dedup_first` in `src/lib.rs`. Keep its signature.

```rust
pub fn dedup_first(xs: &[i32]) -> Vec<i32>
```

Examples:

- `dedup_first(&[3, 1, 3, 2, 1]) == vec![3, 1, 2]`

`xs` is sorted in ascending order and may contain duplicates. Return the smallest index `i` with `xs[i] == t`, or `None` if `t` is absent.

Implement `first_index` in `src/lib.rs`. Keep its signature.

```rust
pub fn first_index(xs: &[i32], t: i32) -> Option<usize>
```

Examples:

- `first_index(&[1, 2, 2, 2, 5], 2) == Some(1)`
- `first_index(&[1, 3], 2) == None`

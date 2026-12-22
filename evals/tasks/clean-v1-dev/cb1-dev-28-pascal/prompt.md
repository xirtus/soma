Return row `n` of Pascal's triangle (row 0 is `[1]`, row 3 is `[1, 3, 3, 1]`), for `n` from 0 to 60.

Implement `pascal_row` in `src/lib.rs`. Keep its signature.

```rust
pub fn pascal_row(n: u32) -> Vec<u64>
```

Examples:

- `pascal_row(0) == vec![1]`
- `pascal_row(3) == vec![1, 3, 3, 1]`

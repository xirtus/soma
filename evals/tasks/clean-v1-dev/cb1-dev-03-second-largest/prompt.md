Return the second largest distinct value in `xs`, or `None` if there are fewer than two distinct values.

Implement `second_largest` in `src/lib.rs`. Keep its signature.

```rust
pub fn second_largest(xs: &[i32]) -> Option<i32>
```

Examples:

- `second_largest(&[3, 1, 3, 2]) == Some(2)`
- `second_largest(&[5, 5]) == None`
- `second_largest(&[]) == None`

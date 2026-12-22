Rearrange `xs` in place into the next permutation in lexicographic order and return true. If `xs` is already the last permutation (sorted in non-increasing order), rearrange it into the first one (ascending order) and return false. Duplicates are allowed.

Implement `next_permutation` in `src/lib.rs`. Keep its signature.

```rust
pub fn next_permutation(xs: &mut Vec<i32>) -> bool
```

Examples:

- `[1, 2, 3] becomes [1, 3, 2] and returns true`
- `[3, 2, 1] becomes [1, 2, 3] and returns false`
- `[1, 1, 5] becomes [1, 5, 1]`

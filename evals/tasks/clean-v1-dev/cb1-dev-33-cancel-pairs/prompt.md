Repeatedly remove two adjacent equal characters from `s` until no such pair is left, and return the result. The order of removals does not change the result (for example `abbaca` becomes `ca`).

Implement `cancel_pairs` in `src/lib.rs`. Keep its signature.

```rust
pub fn cancel_pairs(s: &str) -> String
```

Examples:

- `cancel_pairs("abbaca") == "ca"`
- `cancel_pairs("aaa") == "a"`

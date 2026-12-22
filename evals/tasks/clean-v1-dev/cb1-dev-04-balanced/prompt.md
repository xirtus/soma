Return true when every `(`, `[` and `{` in `s` is closed by the matching bracket in the right order and no closing bracket appears without its opener. Every other character is ignored.

Implement `balanced` in `src/lib.rs`. Keep its signature.

```rust
pub fn balanced(s: &str) -> bool
```

Examples:

- `balanced("a(b[c]{d})") == true`
- `balanced("(]") == false`
- `balanced("((") == false`

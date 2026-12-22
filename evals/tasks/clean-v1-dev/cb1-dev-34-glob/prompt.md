Return true if the whole of `s` matches the pattern `pat`, where `?` matches exactly one character, `*` matches any sequence of characters (including none) and every other character matches only itself. Matching is by character, not by byte.

Implement `glob_match` in `src/lib.rs`. Keep its signature.

```rust
pub fn glob_match(pat: &str, s: &str) -> bool
```

Examples:

- `glob_match("a*c?", "abbcd") == true`
- `glob_match("a?", "a") == false`
- `glob_match("*", "") == true`

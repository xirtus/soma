Return true if `s` reads the same forwards and backwards after removing every character that is not an ASCII letter or digit and ignoring ASCII case. A string with nothing left is a palindrome.

Implement `is_pal` in `src/lib.rs`. Keep its signature.

```rust
pub fn is_pal(s: &str) -> bool
```

Examples:

- `is_pal("A man, a plan, a canal: Panama") == true`
- `is_pal("ab") == false`
- `is_pal(",.") == true`

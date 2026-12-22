Convert `s` to snake_case: insert `_` before every ASCII uppercase letter that is not the first character, and lowercase every ASCII uppercase letter. Leave all other characters as they are.

Implement `to_snake` in `src/lib.rs`. Keep its signature.

```rust
pub fn to_snake(s: &str) -> String
```

Examples:

- `to_snake("parseHttpURL") == "parse_http_u_r_l"`
- `to_snake("Abc") == "abc"`

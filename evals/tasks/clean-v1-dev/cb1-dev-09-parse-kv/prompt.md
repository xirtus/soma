`s` holds segments separated by `;`. A segment that contains `=` is a pair: the key is the text before the first `=` and the value the text after it, each with spaces and tabs trimmed from both ends. Skip segments without `=` and pairs whose trimmed key is empty. Keep the pairs in order, duplicates included.

Implement `parse_kv` in `src/lib.rs`. Keep its signature.

```rust
pub fn parse_kv(s: &str) -> Vec<(String, String)>
```

Examples:

- `parse_kv("a=1; b = x=y ;;c") == [("a", "1"), ("b", "x=y")]`
- `parse_kv(" =3;k=") == [("k", "")]`

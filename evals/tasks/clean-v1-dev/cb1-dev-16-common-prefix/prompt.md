Return the longest string that is a prefix of every string in `ws`, compared character by character. For an empty list return the empty string.

Implement `common_prefix` in `src/lib.rs`. Keep its signature.

```rust
pub fn common_prefix(ws: &[String]) -> String
```

Examples:

- `common_prefix(&["flower", "flow", "flight"]) == "fl"`
- `common_prefix(&["abc"]) == "abc"`

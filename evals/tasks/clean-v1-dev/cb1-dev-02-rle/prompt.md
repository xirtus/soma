Run-length encode `s`: each maximal run of the same character becomes the character followed by the run length in decimal, even when the length is 1. The empty string encodes to the empty string.

Implement `rle` in `src/lib.rs`. Keep its signature.

```rust
pub fn rle(s: &str) -> String
```

Examples:

- `rle("aaabcc") == "a3b1c2"`
- `rle("abab") == "a1b1a1b1"`
- `rle("") == ""`

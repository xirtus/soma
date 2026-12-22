Encode `data` in standard Base64 (alphabet `A-Z a-z 0-9 + /`) with `=` padding so the output length is a multiple of 4. No line breaks.

Implement `base64` in `src/lib.rs`. Keep its signature.

```rust
pub fn base64(data: &[u8]) -> String
```

Examples:

- `base64(b"Man") == "TWFu"`
- `base64(b"Ma") == "TWE="`
- `base64(b"M") == "TQ=="`

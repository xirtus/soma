Shift every ASCII letter in `s` by `shift` places in the alphabet, wrapping around and keeping its case. `shift` may be negative or larger than 26. Every other character is unchanged.

Implement `caesar` in `src/lib.rs`. Keep its signature.

```rust
pub fn caesar(s: &str, shift: i32) -> String
```

Examples:

- `caesar("abz", 1) == "bca"`
- `caesar("Hi!", -1) == "Gh!"`
- `caesar("x", 52) == "x"`

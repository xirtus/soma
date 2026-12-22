Write `x` in binary without leading zeros (0 is `0`), inserting `_` between every group of four digits counted from the right, so 0b1_0110 is written `1_0110`.

Implement `group_bits` in `src/lib.rs`. Keep its signature.

```rust
pub fn group_bits(x: u32) -> String
```

Examples:

- `group_bits(22) == "1_0110"`
- `group_bits(0) == "0"`
- `group_bits(15) == "1111"`
- `group_bits(16) == "1_0000"`

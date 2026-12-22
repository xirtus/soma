Parse a dotted-quad IPv4 address like `192.168.0.1` into a `u32` (first part in the highest byte). Accept exactly four parts separated by single dots. Each part is 1 to 3 ASCII digits with a value of at most 255 and no leading zero unless the part is exactly `0`. Anything else, including spaces or signs, gives `None`.

Implement `parse_ipv4` in `src/lib.rs`. Keep its signature.

```rust
pub fn parse_ipv4(s: &str) -> Option<u32>
```

Examples:

- `parse_ipv4("192.168.0.1") == Some(0xC0A80001)`
- `parse_ipv4("01.2.3.4") == None`
- `parse_ipv4("1.2.3") == None`

`xs` is strictly increasing. Describe it as comma-separated ranges: a run of consecutive integers of length 2 or more becomes `a-b`, a lone value is written alone. No spaces. Empty input gives an empty string. Negative numbers keep their sign, so `-3--1` is the run from -3 to -1.

Implement `ranges` in `src/lib.rs`. Keep its signature.

```rust
pub fn ranges(xs: &[i32]) -> String
```

Examples:

- `ranges(&[1, 2, 3, 5, 7, 8]) == "1-3,5,7-8"`
- `ranges(&[-3, -2, -1, 4]) == "-3--1,4"`

Count the steps the Collatz map takes to reach 1 from `n`: an even number is halved, an odd number becomes 3n + 1. Starting at 1 takes 0 steps. Return `None` for `n == 0`, or if any step would overflow a `u64`.

Implement `collatz_steps` in `src/lib.rs`. Keep its signature.

```rust
pub fn collatz_steps(n: u64) -> Option<u32>
```

Examples:

- `collatz_steps(1) == Some(0)`
- `collatz_steps(6) == Some(8)`
- `collatz_steps(0) == None`

Return the number of days in `month` (1 to 12) of `year` in the proleptic Gregorian calendar, or `None` for a month outside 1 to 12. Leap years are divisible by 4, except century years not divisible by 400. Years may be zero or negative.

Implement `days_in_month` in `src/lib.rs`. Keep its signature.

```rust
pub fn days_in_month(year: i32, month: u32) -> Option<u32>
```

Examples:

- `days_in_month(2024, 2) == Some(29)`
- `days_in_month(1900, 2) == Some(28)`
- `days_in_month(2023, 13) == None`

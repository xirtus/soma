`dav::parse_color` (in `src/dav.rs`) reads a calendar colour such as `#ff8800` or `#ff8800ff` and returns
the first six hex digits as a number.

A fuzzer found that it panics on some text that is not ASCII, for example `"#!!\0\0\0\u{FFFD}"` (as a
Rust string literal). It must return `None` for such input. Valid colours must parse as before.

Change only: `src/dav.rs`.

Split `s` into words: maximal runs of ASCII letters; everything else separates words. Compare words case-insensitively and report them in lowercase. Return the most frequent word with its count; on a tie return the alphabetically smallest. Return `None` when there are no words.

Implement `top_word` in `src/lib.rs`. Keep its signature.

```rust
pub fn top_word(s: &str) -> Option<(String, usize)>
```

Examples:

- `top_word("the cat, The dog") == Some(("the", 2))`
- `top_word("b a") == Some(("a", 1))`
- `top_word("1 2 ?") == None`

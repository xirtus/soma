`parse_sheet` panics when a stylesheet ends inside a block that is never closed and the last character
of the text is longer than one byte. Reported as a fuzzer finding; the smallest case is the three bytes
`7b dc 8c` (an opening brace followed by U+070C).

It must not panic for any unclosed tail. These heads, each followed by any of these tails, must all
parse without a panic:

- heads: `{`, `a{`, `@media screen{`, `@keyframes k{from{`, `@font-face{`, `@supports(x){b{`, `a{color:red;}b{`
- tails: U+070C, `é`, `€`, `😀`, `a`, nothing, `"é`, `/*é`, `'€`

Blocks that are closed must parse exactly as before. The fix belongs in `src/css.rs`.

Change only: `src/css.rs`.

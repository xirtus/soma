`parse` in `src/lib.rs` is meant to be forgiving: malformed markup must never panic.

It does panic on some input. When a tag holds a stray character where an attribute name should be (for
example an `=` or a quote with no name in front of it) and multi-byte UTF-8 text follows, the reader ends
up in the middle of a character and the next string slice panics on a char boundary.

Smallest example: `<a ="""é>`.

Every prefix (cut at any character boundary) of this text must also parse without a panic:

```
<a ="""é ='x'ü "ä" b=ö/>текст<p 日本="語" """€>x</p>
```

What malformed input parses to does not matter. Well-formed input must parse exactly as before.

Change only: `src/lib.rs`.

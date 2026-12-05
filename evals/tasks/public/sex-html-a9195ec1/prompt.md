The style engine in `src/style.rs` does not support CSS custom properties. A stylesheet such as

    :root { --accent: #ff0000; --pad: 7px }
    .card { --accent: #00ff00 }
    div   { background: var(--accent); padding: var(--pad); margin: var(--missing, 3px) }

leaves every `div` with no background, no padding and no margin, because `var(...)` values are not
understood. Add support to the cascade (`compute` and what it uses):

- A declaration whose name starts with `--` defines a custom property on that element. Custom
  properties are inherited by descendants; an element can override one, which affects it and its
  descendants only. Later declarations win, following the existing cascade order (normal, inline,
  `!important`, inline `!important`).
- In every other declaration, each `var(--name)` or `var(--name, fallback)` is replaced by the
  property's current value on that element, or by the fallback (trimmed, everything after the first
  comma) when the property is not defined. The result is then applied like any ordinary value.
  Substitution may appear anywhere in a value, several times, and a custom property's value may itself
  use `var()`.
- If a `var()` has no value and no fallback, the whole declaration does not apply (the property keeps
  what it would have had without that declaration).
- Reference cycles or very deep nesting must not hang or overflow; such a declaration does not apply.

Example with the sheet above: a `div` directly in `body` gets background `#ff0000`, padding 7px and
margin 3px; a `div` inside `<section class=card>` gets background `#00ff00`. `p { color: var(--nope) }`
leaves the paragraph's color as it was.

Everything else about styling stays the same.

Change only: `src/style.rs`.

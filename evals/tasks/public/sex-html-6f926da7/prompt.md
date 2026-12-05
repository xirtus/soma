The CSS selector engine never matches the interactive pseudo-classes: `:hover`, `:focus`,
`:focus-within`, `:checked` and `:disabled` currently make a selector match nothing, and `:enabled` is
ignored (matches everything). Pages cannot restyle as the pointer moves or as form state changes.

Add pointer state to `Dom` in `src/dom.rs`:

    /// The element under the pointer, for `:hover`.
    pub hover: Option<NodeId>,

`Dom::new()` starts it at `None`. Callers set it (and the existing `caret`) directly and restyle.

Then make these pseudo-classes match in `src/css.rs` (selector parsing and matching):

- `:hover`: the element is `dom.hover` or one of its ancestors.
- `:focus` (and `:focus-visible`, treated the same): the element is the focused control, i.e. the node
  in `dom.caret`.
- `:focus-within`: the element is the focused control or one of its ancestors.
- `:checked`: the element has a `checked` attribute, or it is an `<option>` with a `selected`
  attribute.
- `:disabled`: the element is an `input`, `button`, `select`, `textarea`, `option` or `fieldset` with a
  `disabled` attribute.
- `:enabled`: the element is one of those same tags without a `disabled` attribute.

They work in compound selectors, in combinators (`li:hover b`), and inside `:not(...)`. Their
specificity is that of any other pseudo-class. `:visited`, `:active` and `:target` still never match.
Everything else about selectors and styling stays the same.

Change only: `src/css.rs`, `src/dom.rs`.

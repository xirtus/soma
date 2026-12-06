`Page::boxes` in `src/layout.rs` is used for hit testing (which element is under the mouse). Block
boxes, atomic inline boxes (images, inline-blocks, controls) and links get an entry, but a plain inline
element such as a `span`, `em` or `strong` gets none, so the mouse finds its parent instead.

Every inline element that is laid out and not `visibility: hidden` must get a box:

- On each line where it has content, its fragment runs from the x where it starts on that line (or the
  line's start, if it began on an earlier line) to the x where it ends on that line (or the end of the
  line's content, if it continues on the next line). Its own left/right margin, border and padding
  spacing counts as part of the fragment. Vertically the fragment covers the whole line box (line top
  and line height).
- Fragments of zero width, or on lines of zero height, are not recorded. So an empty element such as
  `<em></em>` keeps no box (`None`).
- The element's entry in `Page::boxes` is the bounding box of all its fragments (the existing merge
  in `layout` already does this), so an element wrapped over several lines is taller than one line.

This must not change layout in any way: line breaking, positions, line heights, page height, items,
links and anchors stay exactly as before.

Change only: `src/layout.rs`.

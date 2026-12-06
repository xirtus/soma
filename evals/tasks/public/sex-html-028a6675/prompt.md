Three layout defects in `src/layout.rs`:

1. **Block-level pictures vanish.** A replaced element (`img`, `svg`, `canvas`, `video`, `iframe`,
   `object`, `embed`, `input`, `select`, `textarea`) that is laid out as a block (for example
   `<img src=cat.png style='display:block;width:100px'>`) draws nothing and takes no height. It must be
   drawn exactly as it would be inline (same size rules: CSS size, attributes, intrinsic size with its
   aspect ratio), with its left edge at the block's x and its top at the block's y, keep its vertical
   margins, take its height in the flow so following content goes below it, and still get a link
   rectangle when it is inside a link. With a 200x100 image at `width:100px` and `body` margin 0 that
   is an `Item::Image` at x 0, y 0, 100x50, and the next paragraph's text lies below y 50.

2. **Fragment targets inside lines are lost.** `Page::anchors` only gets `id`s (and `<a name>`) of
   block-level boxes. An inline element with an `id`, and an `<a name=...>` (even an empty one), inside
   a line must also be recorded, with the y of the top of the line box it sits on. If the inline content
   it belongs to produces no line at all (only white space and such targets), record it at the top of
   where that content would start.

3. **Centring one cell moves its neighbours.** Vertical alignment of a table cell (middle by default,
   or `valign`) must move only that cell's own items and links; currently it also shifts every cell
   placed after it in the row. Example: in `<table><tr><td>short<td>a<br>b<br>c</table>` the word
   `short` must sit on the same baseline as `b`, with `a` above and `c` below. The same rule holds for
   `align-items: center` in flex rows: each item moves only its own content.

Everything else must lay out exactly as before.

Change only: `src/layout.rs`.

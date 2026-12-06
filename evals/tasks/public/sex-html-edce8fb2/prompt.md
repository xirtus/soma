Programs that handle mouse input need to know which element is under a point, but a laid-out `Page`
(`src/layout.rs`) records no geometry per element. Add a public field to `Page`:

    /// Each laid-out element's border box (x, y, width, height), by node.
    pub boxes: Vec<Option<[i32; 4]>>,

It has exactly one entry per DOM node (`dom.nodes.len()` entries, indexed by `NodeId`); each entry is
`Some([x, y, width, height])` or `None`.

- A block-level box (including table, row, cell and flex boxes, and the `html`/`body` elements) gets
  its border box: x after its left margin, y at its top (border edge), its used border-box width and
  its height. With `body` margin 0, a `<div style='padding:4px'>` in a 400px page has x 0, y 0,
  width 400.
- An atomic inline box (an image, canvas, control, inline-block...) gets its own box at the position
  where it is drawn, without its margins; so a `<canvas width=100 height=50>` at the start of that div
  is 100x50 at x 4. Elements laid out inside an atomic box (an inline-block's children) get their boxes
  too, moved with it. A replaced element laid out as a block is placed the same way.
- Every link rectangle (`Page::links`) also counts for its `node`; an element with several rectangles
  (a link split over lines) gets the bounding box of all its parts and of any other box it has.
- Elements that are not laid out (`display: none`, or inside one) and elements with
  `visibility: hidden` get `None`. Plain inline elements that are not links may stay `None` for now.

Layout itself (items, links, anchors, sizes) must not change.

Change only: `src/layout.rs`.

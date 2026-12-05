Two defects in computed styles (`src/style.rs`).

1. `font` shorthand. A bare number in front of the size is the weight: `font: 400 18px/1.5 Lato,
   sans-serif` means size 18px, not bold, and `font: 700 1.5em serif` means bold at 1.5em. Today the bare
   number is taken as the font size. A word made only of digits and dots is never a size. The one
   exception is `0`: `font: 0/0 a` still gives a font size of 0.

2. `background-clip: text` (also spelled `-webkit-background-clip: text`) is ignored. With it, the
   background is painted only through the letters. When the last `background-clip` or
   `-webkit-background-clip` declaration that applies to an element is `text` and the element has a
   visible background: if its text colour is fully transparent, the text takes the background colour
   (for a gradient that is its first stop, which is what `background` already computes to), and the
   element's own `background` becomes 0. Example: `em { background: linear-gradient(90deg, #ff0000,
   blue); -webkit-background-clip: text; background-clip: text; color: transparent }` computes to
   `color == 0xFFFF0000` and `background == 0`.

Change only: `src/style.rs`.

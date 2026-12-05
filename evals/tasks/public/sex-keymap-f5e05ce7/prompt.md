Keyboard shortcuts ignore the layout. Programs match shortcuts such as Ctrl+Z against US key codes, so
under German (which swaps Y and Z) Ctrl on the key labelled Z acts as Ctrl+Y.

Add to `Keyboard` in `src/lib.rs`:

    pub fn shortcut_code(&mut self, code: u8) -> u8

It returns the key code a shortcut on `code` should be reported as, for the active layout:

- If the key's plain (unshifted, no AltGr) level on the active layout types an ASCII lowercase letter
  `a`-`z`, return the code of the key that types that same letter on the US layout. Example: on `de`,
  `0x15` (types `z`) gives `0x2C`, and `0x2C` (types `y`) gives `0x15`.
- Otherwise (digits, punctuation, non-Latin letters such as Russian, accented letters, dead keys, keys
  with no meaning, codes outside the table) return `code` unchanged.

So on `us` every code maps to itself, and on `ru` every key keeps its position. Like the other methods,
it works before any layout was chosen (US is the default). Nothing else changes.

Change only: `src/layouts.rs`, `src/lib.rs`.

Two defects in this video editing crate.

1. `doubled_words` in `src/restarts.rs` finds a word said twice in a row ("to the the shop"). It wrongly
   reports a double when a contraction is followed by its stem: in "you can't can you" it flags
   "can't can". For this check a contraction is its own word: compare the plain normalized words with the
   apostrophe removed ("cant" is not "can"). Real doubles, the list of words that are meant to repeat,
   and the pause rule keep working as they do now.

2. `split_edit_ops` in `src/split_edit.rs` makes a J/L cut: it copies a picture clip's sound to an audio
   track and mutes the picture. The copy plays at the default volume (1000) instead of the picture
   clip's own volume. When the picture's volume is not 1000, the returned operations must also give the
   copy that volume (an `Op::SetVolume` on the new clip). A picture at the default volume produces the
   same operations as before.

Change only: `src/restarts.rs`, `src/split_edit.rs`.

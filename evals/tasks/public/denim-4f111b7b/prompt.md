`denim` compresses memory pages into raw LZ4 blocks (`src/lib.rs`). The LZ4 block format has end-of-block
rules: the last 5 bytes are always literals, and the last match must start at least 12 bytes before the
end of the block. Reference decoders reject a block that breaks them.

The compressor honours the first rule but allows a match to start as close as 9 bytes from the end of
the page, so some pages compress to blocks that a strict decoder refuses.

Make the compressor never start a match in the last 12 bytes of the page. Pages must still round-trip.

Change only: `src/lib.rs`.

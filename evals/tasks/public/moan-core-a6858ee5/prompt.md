The step editor needs to know where each step of a pattern starts, in frames of Moan's 48 kHz clock
(`RATE`). Steps are eighth notes; sixteen steps cover two 4/4 bars. Today every caller adds up a truncated
step length, so step positions drift (at 137 BPM step 16 lands several frames early).

Add to `src/midi.rs`:

    pub fn step_frame(bpm: u16, step: u32) -> Result<u32, Error>

It returns the first frame of step `step` (step 0 is frame 0, step 16 is the end of the second bar) at
tempo `bpm`, computed directly from the step number: the exact position rounded down to a whole frame,
never a sum of rounded step lengths. Use 64-bit arithmetic so nothing overflows.

Valid input: `bpm` from 30 to 240 inclusive and `step` from 0 to 16 inclusive. Anything else returns
`Err(Error::Range)`.

Example: at 120 BPM a step is 12000 frames, so step 3 starts at frame 36000.

Change only: `src/midi.rs`.

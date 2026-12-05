`src/poll.rs` decides when a lane's worker polls and when it sleeps, but only for streams of
completions. A single synchronous command (one 4 KiB read on a fast SSD) still always sleeps on the
interrupt, and the interrupt, wake and switch back cost about as much as the command itself. Add a
spin-then-sleep helper that learns how long the device usually takes.

Add to `src/poll.rs`:

```rust
#[derive(Clone, Copy, Debug)]
pub struct Hybrid {
    pub floor: u64,      // always spin at least this long
    pub cap: u64,        // never spin longer than this
    pub spun_hits: u64,  // commands that spinning caught
    pub slept: u64,      // commands that had to sleep
    // private state as you like
}
impl Hybrid {
    pub const fn new(floor: u64, cap: u64) -> Self;
    /// How long to spin before sleeping.
    pub fn spin_budget(&self) -> u64;
    /// A command finished after `took`; `spun` says whether spinning caught it.
    pub fn record(&mut self, took: u64, spun: bool);
    /// The current average completion time.
    pub fn average(&self) -> u64;
}
```

Times are in any unit the caller likes. Rules:

- The average is an exponential moving average: the first recorded time becomes the average; after
  that each new time moves it 1/8 of the way (`avg = avg - avg/8 + took/8`). Very long times may be
  limited to `16 * cap` before they enter the average, so one stuck command cannot dominate it.
- `spin_budget` is `floor` while fewer than 4 times have been recorded, and also `floor` when the
  average is above `cap` (the device is slow right now; sleeping is cheaper). Otherwise it is
  1.5 x the average, clamped to `[floor, cap]`.
- `record` counts the command in `spun_hits` if `spun`, else in `slept`. A new `Hybrid` has no
  history and both counters at 0.

Example: `Hybrid::new(1_000, 100_000)` answers 1 000 at first; after 32 records of 20 000 it answers
about 30 000; after 64 more of 5 000 000 it answers 1 000 again.

The existing `Adaptive` policy does not change.

Change only: `src/poll.rs`.

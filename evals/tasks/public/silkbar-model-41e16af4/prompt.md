`CivilClock` in `src/civil_clock.rs` receives clock updates from one sanctioned producer. Today, when a
`State::Snapshot` update carries fewer seconds than the highest value seen so far, the clock treats it
as a rollback: its state becomes `State::Rollback` and it shows no time.

That is wrong. The producer guards the hardware clock itself and sends an explicit `State::Rollback`
update when that reading goes backwards. A Snapshot below an earlier one is the time keeper's correction
(network time stepping a wrong CMOS clock back) and must be shown.

Expected: an accepted Snapshot update always results in state `Snapshot` with the update's seconds, and
the high-water mark follows it, downwards too. An explicit `Rollback` update still blocks the clock as
before. Publisher checks, duplicates, stale sequences and every other rule stay the same.

Change only: `src/civil_clock.rs`.

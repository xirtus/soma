`boot::boot` in `src/boot.rs` refuses to start on a warm boot: when a previous OS (or an earlier boot)
left WPR2 set, `PFB_WPR2_ADDR_HI` reads non-zero and the boot stops at `Step::Chip` with
`Error::Wpr2Busy`. NVIDIA ships `booter_unload` (the same Booter container format as `booter_load`) to
tear a stale WPR2 down. Use it.

API changes:

- `Firmware` gets a new public field `booter_unload: Option<&'a [u8]>` (the `booter_unload` file;
  `None` when the caller does not have it).
- `Report` gets a new public field `unloaded_wpr2: bool`, true only when a stale WPR2 was torn down.
- `Sizes::for_firmware`: the `booter` buffer must be big enough to stage either Booter, so when
  `booter_unload` is given it is the larger of the two staged lengths (page rounded).

Behaviour in step 1 (chip), when `PFB_WPR2_ADDR_HI` is non-zero:

- Without `booter_unload`: fail at `Step::Chip` with `Error::Wpr2Busy(value read)`, as now.
- With `booter_unload`: run it on SEC2 before anything else, the way step 7 runs `booter_load`
  (signature chosen by the fuse, staged into `mem.booter`), except that both mailboxes are 0 (there
  is no WPR meta address to pass). Any error while doing so fails at `Step::Chip`. Afterwards read
  `PFB_WPR2_ADDR_HI` again: if it is still non-zero, fail at `Step::Chip` with
  `Error::Wpr2Busy(that value)`; otherwise set `unloaded_wpr2` and continue the normal boot (the
  logged steps are unchanged, and `booter_load` later runs on SEC2 as usual).

When WPR2 is clear at the start, nothing changes and `booter_unload` is not run.

Change only: `src/boot.rs`.

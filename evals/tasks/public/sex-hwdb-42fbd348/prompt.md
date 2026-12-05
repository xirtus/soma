On the Alienware x17 R1 the sound controller gets no lease. Its Tiger Lake-H audio (`8086:43c8`) is a
cAVS/DSP part: firmware may report it as class 04:01 (audio device) rather than 04:03 (HD Audio), and
the sound service's manifest in `src/manifest.rs` only takes class 04:03 for HD Audio, so `claim`
returns `None` and sexbell never sees the card. In HDA mode these Intel parts expose the standard HD
Audio registers on BAR0, so the HD Audio driver can run them.

Required:

- An Intel (vendor `0x8086`) device of class 04:01 (any prog-if) is claimed by `Service::Bell` with
  `Lease::Hda`, first slot 20, just like an HD Audio controller.
- An 04:01 audio device from any other vendor stays unclaimed.
- The census in `src/lib.rs` agrees: an Intel 04:01 device that has no exact entry in the table is
  reported as `Service::Bell`, `Support::Driven`. Other vendors' 04:01 devices are reported as before.

Every other claim, slot and census entry stays as it is.

Change only: `src/lib.rs`, `src/manifest.rs`.

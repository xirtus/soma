The display service can now identify AMD graphics chips (Ryzen APUs and Radeon RDNA) and read what
firmware lit, but it needs a view of the chip's register BAR. Today AMD display controllers are leased
to it as identity only (`Lease::Display`).

In `src/manifest.rs`:

- Add a new lease kind `Lease::AmdDisplay` (a view of the start of the register BAR, no command grant,
  no DMA pool).
- The `DISPLAY` manifest must lease every AMD (vendor `0x1002`) display controller as
  `Lease::AmdDisplay` in slot 28. "Display controller" means PCI base class `0x03` with any subclass:
  both a VGA controller (`03:00`) and the `03:80` that a hybrid laptop's discrete GPU reports.
- AMD devices of other classes (for example its HDMI audio function, `04:03`) are not Display's.
- Existing display leases (virtio-gpu, the Intel display engines) are unchanged, and other vendors'
  display controllers stay identity only.

Change only: `src/manifest.rs`.

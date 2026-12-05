The display service now has a driver step for Intel Tiger Lake graphics: it reads the display registers
that firmware programmed. Today every Intel display controller is still leased to it as identity only
(`Lease::Display`), so the driver never gets its register view.

In `src/manifest.rs`:

- Add a new lease kind `Lease::IntelDisplay` (an Intel display engine: a view of BAR0's display
  registers, no command grant, no DMA pool).
- The `DISPLAY` manifest must lease these Tiger Lake UHD / Iris Xe graphics ids (vendor `0x8086`) as
  `Lease::IntelDisplay` in slot 27: `0x9a40`, `0x9a49`, `0x9a60`, `0x9a68`, `0x9a70`, `0x9a78`.
- virtio-gpu keeps its current lease and slot. Every other display controller, including other Intel
  GPUs (for example `8086:3e9b`), stays `Lease::Display` (identity only, slot 0).

Change only: `src/manifest.rs`.

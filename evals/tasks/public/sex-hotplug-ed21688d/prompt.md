`plan::plan` in `src/plan.rs` places the BARs of hot-plugged PCI devices into two windows: a memory
window (always below 4 GiB) and, when it is open, a prefetchable window.

Bug: a prefetchable BAR that is only 32 bits wide (`wide: false`) is placed in the prefetchable window
even when that window lies above 4 GiB, an address the BAR cannot hold.

Expected: a prefetchable BAR that is not wide uses the prefetchable window only when that whole window
ends below 4 GiB. Otherwise it is placed in the memory window, like a non-prefetchable BAR. Wide (64-bit)
prefetchable BARs keep using the prefetchable window as before.

Example: memory window base `0xc000_0000` size 2 MiB, prefetchable window base `0x40_0000_0000` size
1 GiB; a device with BAR 0 = 1 MiB prefetchable not wide, and BAR 2 = 1 MiB prefetchable wide. BAR 0
must land at `0xc000_0000` and BAR 2 at `0x40_0000_0000`.

Change only: `src/plan.rs`.

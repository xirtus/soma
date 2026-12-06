sexnet now has an Intel Wi-Fi driver that starts the chip's firmware (it cannot join a network yet).
BOOT never leases Intel Wi-Fi chips to it, and the hardware report still calls them planned.

In `src/manifest.rs`:

- Add a lease kind `Lease::Wifi` (BAR0, command grant, its own DMA pool and the firmware pack).
- The `NET` manifest must lease every Intel (vendor `0x8086`) network controller of class `02:80`
  (any prog-if) as `Lease::Wifi`, first device in slot 22. Wired NIC leases do not change. Other
  makers' Wi-Fi chips stay unclaimed.

In `src/lib.rs`:

- These Intel Wi-Fi chips become `Support::InProgress` (were `Planned`); names and service unchanged:
  `2725`, `2723`, `43f0`, `a0f0`, `51f0`, `51f1`, `7af0`. The Wi-Fi 7 BE200 (`272b`) stays `Planned`.
- `advice` for an Intel `02:80` device should say the driver is in progress (the chip starts its
  firmware but cannot join a network yet) and must still tell the user to use Ethernet (the text must
  contain the word `Ethernet`). Other makers' Wi-Fi keeps an Ethernet hint too.

Change only: `src/lib.rs`, `src/manifest.rs`.

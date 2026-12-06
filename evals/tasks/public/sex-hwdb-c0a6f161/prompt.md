SexOS gets a new service, Saddle, that hosts third-party drivers built on a driver SDK. BOOT must be
able to lease devices to it, but the crate has no such service, lease kind or manifest.

Add, as public API:

- In `src/lib.rs`: a variant `Service::Saddle`, whose `name()` is `"saddle"`. Also describe QEMU's
  "edu" teaching device, `1234:11e8`, as owned by `Saddle` and `Driven` (model name of your choice).
- In `src/manifest.rs`:
  - a lease kind `Lease::Generic`: any device, BAR0, memory and bus-master command bits, a DMA pool of
    its own; the kernel knows nothing else about the device;
  - `pub const SADDLE_SLOT: u64 = 24;` the slot where Saddle reads its first device;
  - `pub const SADDLE: Manifest` for `Service::Saddle`, at most 8 devices, 1 interrupt vector each. It
    claims devices by exact vendor and device id only, always with `Lease::Generic` and `SADDLE_SLOT`.
    For now it holds one entry: the edu device `1234:11e8` (its class is `00:ff`).
  - `SADDLE` is the last entry of `ALL`, so it never takes a device a system service drives. No other
    manifest uses `Lease::Generic`.

Every other claim and description stays as it is.

Change only: `src/lib.rs`, `src/manifest.rs`.

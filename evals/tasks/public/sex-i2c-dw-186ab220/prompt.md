The DesignWare I2C driver cannot yet drive the AMD FCH I2C controllers (ACPI `AMDI0010`, `AMDI0019`,
and the older `AMD0010`), whose firmware rarely gives SCL counts. Add what is needed, the way Linux
does it.

In `src/timing.rs`:

- `pub const AMD_FCH_HZ: u32 = 150_000_000;` (input clock of `AMDI0010` and `AMDI0019`) and
  `pub const AMD_CZ_HZ: u32 = 133_000_000;` (input clock of `AMD0010`).
- `pub fn amd_clock(hid: &str) -> Option<u32>`: the input clock for those three ACPI `_HID`s, `None` for
  any other id.
- `pub fn linux_counts(clock_hz: u32, speed: Speed) -> Counts`: the counts Linux uses when firmware gives
  none, with its default 300 ns fall time. With tHIGH/tLOW = 4000/4700 ns (standard) or 600/1300 ns
  (fast), and the clock taken in kHz (`clock_hz / 1000`):
  `high + 3 = round(kHz * (tHIGH + 300) / 1_000_000)` and
  `low + 1 = round(kHz * (tLOW + 300) / 1_000_000)`, rounded to nearest; never below 0, at most
  0xffff. `sda_hold` is always 0. For 150 MHz fast mode this gives high 132, low 239.

In `src/lib.rs`, add `pub fn keep_sda_hold(&mut self) -> u32` to `Controller`, meant to be called right
after `Controller::new` (while the controller is still disabled) when firmware named no hold time. It
keeps the controller's own `IC_SDA_HOLD` value, but on blocks whose `IC_COMP_VERSION` is at least
`0x3131_312A` (version "1.11*", which has an RX hold field in bits 23:16) and whose RX hold field is 0,
it sets the RX hold to 1 (writes `IC_SDA_HOLD` with bit 16 added). Older blocks, or a non-zero RX hold,
are left untouched. It returns the `IC_SDA_HOLD` value now in use.

Everything else (the existing `counts`, `intel_clock`, transfers) stays as it is.

Change only: `src/lib.rs`, `src/timing.rs`.

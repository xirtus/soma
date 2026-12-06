// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! SCL clock counts from the controller's input clock, for firmware that gives none.
//!
//! Firmware usually names exact counts (`SSCN`, `FMCN` on the controller's ACPI
//! device); use those when present. Otherwise these counts keep every I2C timing
//! minimum (tLOW 4.7/1.3 µs, tHIGH 4.0/0.6 µs) and never run the bus above its rate,
//! whatever the rise time.
use crate::{Counts, Speed};

/// Input clock of Intel Serial IO I2C from Ice Lake/Tiger Lake/Alder Lake on (100 MHz).
pub const INTEL_TGL_HZ: u32 = 100_000_000;
/// Cannon Lake and Comet Lake run it at 216 MHz.
pub const INTEL_CNL_HZ: u32 = 216_000_000;

/// The input clock of an Intel Serial IO I2C function, by PCI product id.
pub fn intel_clock(device: u16) -> u32 {
    match device {
        // Cannon Lake and Comet Lake PCH (LP and H).
        0x9dc5 | 0x9dc6 | 0x9de8..=0x9deb | 0xa368 | 0xa369 | 0xa36a | 0xa36b
        | 0x02c5 | 0x02c6 | 0x02e8..=0x02eb | 0x06e8..=0x06eb | 0xa3e0..=0xa3e3 => INTEL_CNL_HZ,
        // Sunrise Point / Kaby Lake PCH.
        0x9d60..=0x9d65 | 0xa160..=0xa166 => 120_000_000,
        _ => INTEL_TGL_HZ,
    }
}

fn cycles(clock_hz: u32, ns: u32) -> u32 { ((clock_hz as u64 * ns as u64 + 999_999_999) / 1_000_000_000) as u32 }

/// Counts for `speed` at `clock_hz`, with an SDA hold of `hold_ns`.
pub fn counts(clock_hz: u32, speed: Speed, hold_ns: u32) -> Counts {
    let (rate, low_min, high_min) = match speed { Speed::Standard => (100_000, 4700, 4000), Speed::Fast => (400_000, 1300, 600) };
    let period = clock_hz.div_ceil(rate);
    // The controller adds about 8 clocks of its own to each SCL period.
    let low = cycles(clock_hz, low_min).max(period * 55 / 100);
    let high = period.saturating_sub(low + 8).max(cycles(clock_hz, high_min));
    Counts { high: high.min(0xffff) as u16, low: low.min(0xffff) as u16, sda_hold: cycles(clock_hz, hold_ns).min(0xffff) as u16 }
}

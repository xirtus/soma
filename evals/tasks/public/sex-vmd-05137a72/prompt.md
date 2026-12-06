`configure` in `src/lib.rs` only works when the VMD domain starts at bus 0. On most laptops VMCONFIG
puts the domain at bus 128 or 224 (`bus_start`). Config accesses through the CFGBAR are relative to
the domain's first bus, which is what `ConfigSpace` takes, but a bridge's primary, secondary and
subordinate bus number register (offset 0x18) holds absolute bus numbers. `configure` writes relative
numbers there, so with a non-zero start the bridges route nothing and the drives behind them are
never found.

Change the signature to take the domain's first bus:

```rust
pub fn configure<C: ConfigSpace>(cfg: &mut C, first_bus: u8, buses: u16, membar1: Window,
    membar2: Window, out: &mut [Device]) -> Result<usize, Error>
```

- Every bus number written into a bridge's 0x18 register (primary, secondary, and subordinate, both
  the temporary "open to the end" value during the walk and the final one) is `first_bus +` the
  relative number. The top byte of the register is kept as now.
- `ConfigSpace` reads and writes still use relative bus numbers, and `Device::bus` in `out` stays
  relative.
- `buses` is clipped so the domain never goes past bus 255: at most `256 - first_bus` buses are used
  (for example only 32 from bus 224, even if `buses` is 64).

With `first_bus` 0 everything behaves exactly as before.

Change only: `src/lib.rs`.

Devices behind Intel VMD (`src/lib.rs`) cannot get interrupts yet. When VMD remaps MSI (VMCONFIG bit
1), a child device's MSI-X entry does not name a CPU: it names one of VMD's own MSI-X vectors, and VMD
raises that entry. Add the pieces the bus driver needs for this:

- `pub const VMCONFIG_MSI_REMAP: u32` - the VMCONFIG bit that turns remapping on (bit 1, value 2).
- `pub fn child_msi(index: u16) -> (u32, u32)` - the (address, data) a child writes into its MSI-X
  entry to raise VMD vector `index`: address `0xFEE0_0000` with the low 8 bits of `index` in the
  destination field (address bits 19:12), and data 0. Example: `child_msi(31) == (0xFEE1_F000, 0)`.
- `pub struct Vectors` (derive `Clone, Copy, Debug, PartialEq, Eq`; fields private), which hands
  out VMD's vectors to children in order:
  - `pub fn new(size: u16) -> Self` - `size` is the number of entries in VMD's MSI-X table; at most
    256 are usable (the index travels in 8 bits).
  - Vector 0 is never handed out (it carries VMD's own events on client parts); children get vectors
    from 1 up to the table's last entry.
  - `pub fn free(&self) -> u16` - how many vectors are still available (`new(4).free() == 3`,
    `new(1).free() == 0`, `new(4096).free() == 255`).
  - `pub fn take(&mut self, n: u16) -> Option<u16>` - `n` consecutive vectors, returning the first;
    `None` (and nothing taken) if `n` is 0 or fewer than `n` are left.

Nothing else changes.

Change only: `src/lib.rs`.

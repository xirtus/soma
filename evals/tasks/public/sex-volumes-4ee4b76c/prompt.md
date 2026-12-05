When a disk from a Windows machine holds BitLocker-encrypted partitions, `scan` in `src/lib.rs`
silently skips them, and the person cannot tell why Windows' files are missing from `/media`. These
volumes cannot be opened without the recovery key, but they can at least be found and named.

Add to `src/lib.rs`:

```rust
pub fn bitlocker(disk: &mut dyn Disk) -> Result<Vec<(u64, u64)>>
```

It returns `(start, len)`, in sectors, of every partition in the disk's partition table (MBR or GPT,
as `scan` reads it) whose first sector carries the BitLocker signature `-FVE-FS-` at bytes 3..11,
where a filesystem's boot sector would hold its OEM name (`NTFS    `, `EXFAT   `). Partitions are
listed in table order. Partitions of length 0 and partitions whose first sector cannot be read are
skipped. An error reading the partition table itself is returned. A disk without a partition table
gives an empty list.

Nothing else changes.

Change only: `src/lib.rs`.

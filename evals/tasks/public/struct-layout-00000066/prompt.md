A device firmware writes fixed-size records to disk straight from this C struct (x86-64 System V ABI, multi-byte integers stored **little-endian**):

```c
struct record {
    uint8_t level;
    uint8_t vendor[2];
    int16_t offset;
    uint64_t port;
    uint16_t addr;
} __attribute__((packed));
```

The struct is packed: there is no padding anywhere.

Here is one record as dumped from a disk image:

```
0000  47 29 2c 49 89 8e 31 9e 78 e0 02 d3 8c 98 d1
```

It decodes to:

- `level` = 71
- `vendor` = [0x29, 0x2c]
- `offset` = -30391
- `port` = 10147457548515422606
- `addr` = 53656

Finish `src/lib.rs`: set `SIZE` to the record size in bytes and implement `parse`. Keep the `Record` struct and the function signature as they are.

A device firmware writes fixed-size records to disk straight from this C struct (x86-64 System V ABI, multi-byte integers stored **little-endian**):

```c
struct record {
    int32_t base;
    int8_t ident;
    uint8_t rev;
    uint16_t seq;
    int16_t limit;
    uint64_t mode;
    uint8_t crc[5];
    uint8_t owner[2];
};
```

The struct is NOT packed: the compiler inserted its usual alignment padding between fields and at the end. Padding bytes hold garbage and must be ignored.

Here is one record as dumped from a disk image:

```
0000  e5 41 00 3a c1 5a 88 64 71 e3 53 10 99 39 f7 82
0010  eb 73 91 88 04 68 e9 e3 5a 0e 7f 9b 1f 10 de b0
```

It decodes to:

- `base` = 973095397
- `ident` = -63
- `rev` = 90
- `seq` = 25736
- `limit` = -7311
- `mode` = 16422771884863615979
- `crc` = [0x5a, 0x0e, 0x7f, 0x9b, 0x1f]
- `owner` = [0x10, 0xde]

Finish `src/lib.rs`: set `SIZE` to the record size in bytes and implement `parse`. Keep the `Record` struct and the function signature as they are.

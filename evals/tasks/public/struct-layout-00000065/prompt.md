A device firmware writes fixed-size records to disk straight from this C struct (x86-64 System V ABI, multi-byte integers stored **big-endian**):

```c
struct record {
    uint64_t seq;
    uint8_t count[6];
    uint8_t rev[6];
    int8_t flags;
};
```

The struct is NOT packed: the compiler inserted its usual alignment padding between fields and at the end. Padding bytes hold garbage and must be ignored.

Here is one record as dumped from a disk image:

```
0000  03 3a cb 48 c5 bf ce 52 b6 c1 1f b8 eb ab ee 7b
0010  a2 a3 fc 45 32 85 52 6f
```

It decodes to:

- `seq` = 232721844178767442
- `count` = [0xb6, 0xc1, 0x1f, 0xb8, 0xeb, 0xab]
- `rev` = [0xee, 0x7b, 0xa2, 0xa3, 0xfc, 0x45]
- `flags` = 50

Finish `src/lib.rs`: set `SIZE` to the record size in bytes and implement `parse`. Keep the `Record` struct and the function signature as they are.

A device firmware writes fixed-size records to disk straight from this C struct (x86-64 System V ABI, multi-byte integers stored **big-endian**):

```c
struct record {
    uint8_t port[5];
    int8_t crc;
    uint64_t ident;
    uint8_t state;
    int32_t base;
    uint8_t stamp[7];
    uint32_t seq;
    uint16_t addr;
    int64_t kind;
};
```

The struct is NOT packed: the compiler inserted its usual alignment padding between fields and at the end. Padding bytes hold garbage and must be ignored.

Here is one record as dumped from a disk image:

```
0000  d9 64 83 a5 be d6 54 ff fb 72 8e c3 d0 2e 39 a9
0010  9a ce 0b bc e6 3f 07 0d f3 3b 13 ba 01 35 9f 43
0020  e7 6b a1 b6 9e da 7f fb c0 e3 e5 f1 47 8c 9e 93
```

It decodes to:

- `port` = [0xd9, 0x64, 0x83, 0xa5, 0xbe]
- `crc` = -42
- `ident` = 18118701222527383977
- `state` = 154
- `base` = -432077043
- `stamp` = [0xf3, 0x3b, 0x13, 0xba, 0x01, 0x35, 0x9f]
- `seq` = 3882590646
- `addr` = 40666
- `kind` = -4547538374263791981

Finish `src/lib.rs`: set `SIZE` to the record size in bytes and implement `parse`. Keep the `Record` struct and the function signature as they are.

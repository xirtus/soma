A sensor bridge speaks a small framed protocol over a serial line. Each frame is:

1. Magic: the two bytes `0x78 0x41`.
2. Length: 1 byte. It holds the length of the **payload only** in bytes.
3. Payload.
4. Checksum over everything before it (magic, length and payload): two bytes, big-endian: the sum of every covered byte, modulo 65536.

Implement `decode` in `src/lib.rs`. Rules, checked in this order:

- Fewer than 3 bytes in the buffer: `Err(Error::Short)`.
- Wrong magic: `Err(Error::BadMagic)`.
- The buffer ends before the frame's checksum does: `Err(Error::Short)`.
- Checksum mismatch: `Err(Error::BadChecksum)`.
- Otherwise return the payload slice. Bytes after the frame are ignored.

Two captured frames:

```
0000  78 41 08 36 11 76 cf b3 f2 c5 57 05 0e
```
payload: `36 11 76 cf b3 f2 c5 57`

```
0000  78 41 13 80 6e f6 be 51 a7 81 61 49 e1 b7 7b a6
0010  7f 5a 32 67 16 6a 0a 3c
```
payload: `80 6e f6 be 51 a7 81 61 49 e1 b7 7b a6 7f 5a 32 67 16 6a`

Keep the `Error` enum and the function signature as they are.

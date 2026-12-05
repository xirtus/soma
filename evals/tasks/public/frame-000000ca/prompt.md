A sensor bridge speaks a small framed protocol over a serial line. Each frame is:

1. Magic: the two bytes `0xf0 0xfb`.
2. Length: 2 bytes, big-endian. It holds the length of the **payload only** in bytes.
3. Payload.
4. Checksum over everything before it (magic, length and payload): one byte: the sum of every covered byte, modulo 256.

Implement `decode` in `src/lib.rs`. Rules, checked in this order:

- Fewer than 4 bytes in the buffer: `Err(Error::Short)`.
- Wrong magic: `Err(Error::BadMagic)`.
- The buffer ends before the frame's checksum does: `Err(Error::Short)`.
- Checksum mismatch: `Err(Error::BadChecksum)`.
- Otherwise return the payload slice. Bytes after the frame are ignored.

Two captured frames:

```
0000  f0 fb 00 04 08 d8 cd be 5a
```
payload: `08 d8 cd be`

```
0000  f0 fb 00 13 92 b4 7f e7 31 47 99 d2 45 91 e4 8c
0010  4c ff f2 40 6f f0 68 17
```
payload: `92 b4 7f e7 31 47 99 d2 45 91 e4 8c 4c ff f2 40 6f f0 68`

Keep the `Error` enum and the function signature as they are.

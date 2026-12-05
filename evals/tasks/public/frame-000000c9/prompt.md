A sensor bridge speaks a small framed protocol over a serial line. Each frame is:

1. Magic: the two bytes `0x54 0x9b`.
2. Length: 1 byte. It holds the length of the **payload only** in bytes.
3. Payload.
4. Checksum over everything before it (magic, length and payload): one byte: the sum of every covered byte, modulo 256.

Implement `decode` in `src/lib.rs`. Rules, checked in this order:

- Fewer than 3 bytes in the buffer: `Err(Error::Short)`.
- Wrong magic: `Err(Error::BadMagic)`.
- The buffer ends before the frame's checksum does: `Err(Error::Short)`.
- Checksum mismatch: `Err(Error::BadChecksum)`.
- Otherwise return the payload slice. Bytes after the frame are ignored.

Two captured frames:

```
0000  54 9b 07 b0 5a 5d b0 79 2a 71 21
```
payload: `b0 5a 5d b0 79 2a 71`

```
0000  54 9b 12 e2 e8 bd 68 15 79 99 33 52 c1 db 08 7c
0010  74 8f 63 99 0b c6
```
payload: `e2 e8 bd 68 15 79 99 33 52 c1 db 08 7c 74 8f 63 99 0b`

Keep the `Error` enum and the function signature as they are.

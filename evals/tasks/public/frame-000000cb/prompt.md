A sensor bridge speaks a small framed protocol over a serial line. Each frame is:

1. Magic: the two bytes `0xff 0x38`.
2. Length: 1 byte. It holds the length of the **whole frame** in bytes (magic, length field, payload and checksum; so an empty payload has length 4). A length below 4 can never be valid: return `Error::Short`.
3. Payload.
4. Checksum over everything before it (magic, length and payload): one byte: the XOR of every covered byte.

Implement `decode` in `src/lib.rs`. Rules, checked in this order:

- Fewer than 3 bytes in the buffer: `Err(Error::Short)`.
- Wrong magic: `Err(Error::BadMagic)`.
- The buffer ends before the frame's checksum does: `Err(Error::Short)`.
- Checksum mismatch: `Err(Error::BadChecksum)`.
- Otherwise return the payload slice. Bytes after the frame are ignored.

Two captured frames:

```
0000  ff 38 0d ab d1 d1 b0 34 bf f6 27 85 0e
```
payload: `ab d1 d1 b0 34 bf f6 27 85`

```
0000  ff 38 18 d1 1b 69 93 da 80 1e b9 34 80 bd 5b a5
0010  14 46 ae b2 5a 82 88 fb
```
payload: `d1 1b 69 93 da 80 1e b9 34 80 bd 5b a5 14 46 ae b2 5a 82 88`

Keep the `Error` enum and the function signature as they are.

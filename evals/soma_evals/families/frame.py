# SPDX-License-Identifier: Apache-2.0
"""Protocol family: decode a length-prefixed, checksummed wire frame from a written spec and samples."""
import random

from .common import cargo_toml, hexdump


def _ck(kind, data):
    if kind == "xor8":
        x = 0
        for b in data:
            x ^= b
        return bytes([x])
    if kind == "sum8":
        return bytes([sum(data) & 0xff])
    if kind == "sum16":
        return (sum(data) & 0xffff).to_bytes(2, "big")
    s1 = s2 = 0  # fletcher16
    for b in data:
        s1 = (s1 + b) % 255
        s2 = (s2 + s1) % 255
    return bytes([s2, s1])


_CK_DOC = {
    "xor8": "one byte: the XOR of every covered byte",
    "sum8": "one byte: the sum of every covered byte, modulo 256",
    "sum16": "two bytes, big-endian: the sum of every covered byte, modulo 65536",
    "fletcher16": ("two bytes, Fletcher-16: start with `s1 = 0, s2 = 0`; for each covered byte `b` do "
                   "`s1 = (s1 + b) % 255` then `s2 = (s2 + s1) % 255`; the stored bytes are `s2` then `s1`"),
}
_CK_RS = {
    "xor8": "    let c = data.iter().fold(0u8, |a, b| a ^ b);\n    ck == [c]",
    "sum8": "    let c = data.iter().fold(0u8, |a, b| a.wrapping_add(*b));\n    ck == [c]",
    "sum16": "    let c = data.iter().fold(0u16, |a, b| a.wrapping_add(*b as u16));\n    ck == c.to_be_bytes()",
    "fletcher16": ("    let (mut s1, mut s2) = (0u32, 0u32);\n    for b in data {\n        s1 = (s1 + *b as u32) % 255;\n"
                   "        s2 = (s2 + s1) % 255;\n    }\n    ck == [s2 as u8, s1 as u8]"),
}


def generate(seed: int):
    rng = random.Random(f"frame:{seed}")
    magic = bytes([rng.randrange(1, 256), rng.randrange(1, 256)])
    lw = rng.choice([1, 2])
    endian = rng.choice(["little", "big"])
    whole = rng.random() < 0.5
    ck = rng.choice(list(_CK_DOC))
    cw = 1 if ck in ("xor8", "sum8") else 2
    hdr = 2 + lw
    over = hdr + cw

    def enc(payload):
        n = len(payload) + over if whole else len(payload)
        h = magic + n.to_bytes(lw, endian)
        return h + payload + _ck(ck, h + payload)

    def pl(n):
        return bytes(rng.randrange(256) for _ in range(n))

    e = "le" if endian == "little" else "be"
    len_rs = "buf[2] as usize" if lw == 1 else f"u16::from_{e}_bytes([buf[2], buf[3]]) as usize"
    body_len = (f"    if n < {over} {{\n        return Err(Error::Short);\n    }}\n    let plen = n - {over};\n"
                if whole else "    let plen = n;\n")
    head = ("//! Wire frame decoder.\n\n#[derive(Debug, Clone, Copy, PartialEq, Eq)]\npub enum Error {\n"
            "    /// The buffer ends before the frame does (or the length field is impossibly small).\n    Short,\n"
            "    /// The first two bytes are not the magic.\n    BadMagic,\n"
            "    /// The frame is complete but its checksum is wrong.\n    BadChecksum,\n}\n\n"
            "/// Decode the frame at the start of `buf` and return its payload.\n"
            "pub fn decode(buf: &[u8]) -> Result<&[u8], Error> {\n")
    stub = head + "    let _ = buf;\n    todo!()\n}\n"
    sol = (head + f"    if buf.len() < {hdr} {{\n        return Err(Error::Short);\n    }}\n"
           f"    if buf[0] != 0x{magic[0]:02x} || buf[1] != 0x{magic[1]:02x} {{\n        return Err(Error::BadMagic);\n    }}\n"
           f"    let n = {len_rs};\n{body_len}"
           f"    let end = {hdr} + plen;\n    if buf.len() < end + {cw} {{\n        return Err(Error::Short);\n    }}\n"
           f"    if !check(&buf[..end], &buf[end..end + {cw}]) {{\n        return Err(Error::BadChecksum);\n    }}\n"
           f"    Ok(&buf[{hdr}..end])\n}}\n\nfn check(data: &[u8], ck: &[u8]) -> bool {{\n{_CK_RS[ck]}\n}}\n")

    s1, s2 = pl(rng.randint(3, 9)), pl(rng.randint(10, 20))
    f1, f2 = enc(s1), enc(s2)
    t = ["use framedec::{decode, Error};\n"]

    def case(name, buf, expect):
        t.append(f"#[test]\nfn {name}() {{\n    let buf: &[u8] = &{list(buf)};\n    assert_eq!(decode(buf), {expect});\n}}\n")

    def ok(p):
        return f"Ok(&{list(p)}[..])" if p else "Ok(&[][..])"

    names = []
    for i, p in enumerate([s1, s2, pl(rng.randint(1, 40)), pl(rng.randint(41, 90))]):
        case(f"valid_{i}", enc(p), ok(p)); names.append(f"valid_{i}")
    case("empty_payload", enc(b""), ok(b"")); names.append("empty_payload")
    p = pl(12)
    case("trailing_bytes_ignored", enc(p) + pl(5), ok(p)); names.append("trailing_bytes_ignored")
    case("short_header", enc(p)[:hdr - 1], "Err(Error::Short)"); names.append("short_header")
    case("empty_buffer", b"", "Err(Error::Short)"); names.append("empty_buffer")
    case("truncated_payload", enc(p)[:-cw - 3], "Err(Error::Short)"); names.append("truncated_payload")
    case("truncated_checksum", enc(p)[:-1], "Err(Error::Short)"); names.append("truncated_checksum")
    bad = bytearray(enc(p)); bad[0] ^= 0x40
    case("bad_magic", bytes(bad), "Err(Error::BadMagic)"); names.append("bad_magic")
    bad = bytearray(enc(p)); bad[hdr + 4] ^= 0x01
    case("corrupt_payload", bytes(bad), "Err(Error::BadChecksum)"); names.append("corrupt_payload")
    bad = bytearray(enc(p)); bad[-1] ^= 0x80
    case("corrupt_checksum", bytes(bad), "Err(Error::BadChecksum)"); names.append("corrupt_checksum")
    # magic is checked before length: a wrong magic on a truncated frame is still BadMagic
    bad = bytearray(enc(p)[:hdr + 2]); bad[1] ^= 0x01
    case("bad_magic_beats_short", bytes(bad), "Err(Error::BadMagic)"); names.append("bad_magic_beats_short")
    if whole:
        tiny = magic + (over - 1).to_bytes(lw, endian) + pl(cw + 2)
        case("impossible_length", tiny, "Err(Error::Short)"); names.append("impossible_length")

    lendoc = (f"the length of the **whole frame** in bytes (magic, length field, payload and checksum; so an "
              f"empty payload has length {over}). A length below {over} can never be valid: return `Error::Short`"
              if whole else "the length of the **payload only** in bytes")
    prompt = (
        "A sensor bridge speaks a small framed protocol over a serial line. Each frame is:\n\n"
        f"1. Magic: the two bytes `0x{magic[0]:02x} 0x{magic[1]:02x}`.\n"
        f"2. Length: {lw} byte{'s, ' + endian + '-endian' if lw == 2 else ''}. It holds {lendoc}.\n"
        "3. Payload.\n"
        f"4. Checksum over everything before it (magic, length and payload): {_CK_DOC[ck]}.\n\n"
        "Implement `decode` in `src/lib.rs`. Rules, checked in this order:\n\n"
        f"- Fewer than {hdr} bytes in the buffer: `Err(Error::Short)`.\n"
        "- Wrong magic: `Err(Error::BadMagic)`.\n"
        "- The buffer ends before the frame's checksum does: `Err(Error::Short)`.\n"
        "- Checksum mismatch: `Err(Error::BadChecksum)`.\n"
        "- Otherwise return the payload slice. Bytes after the frame are ignored.\n\n"
        f"Two captured frames:\n\n```\n{hexdump(f1)}\n```\npayload: `{s1.hex(' ')}`\n\n"
        f"```\n{hexdump(f2)}\n```\npayload: `{s2.hex(' ')}`\n\n"
        "Keep the `Error` enum and the function signature as they are."
    )
    return {
        "id": f"frame-{seed & 0xffffffff:08x}", "kind": "implement",
        "title": "Decode a length-prefixed, checksummed wire frame",
        "domains": ["rust", "protocols", "parsing"], "prompt": prompt, "editable": ["src/lib.rs"],
        "verify": {"type": "cargo_test", "timeout_s": 180, "expect_tests": names},
        "workspace": {"Cargo.toml": cargo_toml("framedec"), "src/lib.rs": stub},
        "hidden": {"overlay/tests/hidden.rs": "\n".join(t)},
        "solution": {"src/lib.rs": sol},
        "source": {"origin": "generator", "family": "frame", "seed": str(seed), "license": "CC0-1.0"},
    }

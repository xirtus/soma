# SPDX-License-Identifier: Apache-2.0
"""RE family: recover a binary record layout (alignment, padding, packing, byte order) and parse it."""
import random

from .common import cargo_toml, hexdump

_INTS = {"u8": 1, "u16": 2, "u32": 4, "u64": 8, "i8": 1, "i16": 2, "i32": 4, "i64": 8}
_C = {"u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t", "u64": "uint64_t",
      "i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t"}
_NAMES = ["flags", "kind", "len", "seq", "crc", "offset", "stamp", "owner", "mode", "count", "addr",
          "port", "level", "state", "ident", "slot", "gen", "mask", "base", "limit", "vendor", "rev"]


def _layout(fields, packed):
    off, out, maxal = 0, [], 1
    for name, ty, n in fields:
        size = n if ty == "bytes" else _INTS[ty]
        al = 1 if (packed or ty == "bytes") else size
        maxal = max(maxal, al)
        off = (off + al - 1) // al * al
        out.append((name, ty, n, off, size))
        off += size
    return out, (off + maxal - 1) // maxal * maxal


def _rty(ty, n):
    return f"[u8; {n}]" if ty == "bytes" else ty


def _decode(buf, lay, endian):
    vals = {}
    for name, ty, n, off, size in lay:
        raw = buf[off:off + size]
        vals[name] = list(raw) if ty == "bytes" else int.from_bytes(raw, endian, signed=ty.startswith("i"))
    return vals


def _lit(lay, vals):
    parts = []
    for name, ty, n, _, _ in lay:
        v = vals[name]
        parts.append(f"{name}: [{', '.join(f'0x{x:02x}' for x in v)}]" if ty == "bytes" else f"{name}: {v}")
    return "Record { " + ", ".join(parts) + " }"


def generate(seed: int):
    rng = random.Random(f"struct-layout:{seed}")
    packed = rng.random() < 0.4
    endian = rng.choice(["little", "big"])
    names = rng.sample(_NAMES, rng.randint(4, 9))
    fields = []
    for nm in names:
        if rng.random() < 0.2:
            fields.append((nm, "bytes", rng.randint(2, 7)))
        else:
            fields.append((nm, rng.choice(list(_INTS)), 0))
    if not any(t in ("u16", "u32", "u64", "i16", "i32", "i64") for _, t, _ in fields):
        fields[0] = (fields[0][0], "u32", 0)
    lay, size = _layout(fields, packed)
    e = "le" if endian == "little" else "be"

    cdecl = "\n".join(f"    {'uint8_t' if ty == 'bytes' else _C[ty]} {nm}{f'[{n}]' if ty == 'bytes' else ''};"
                      for nm, ty, n in fields)
    attr = " __attribute__((packed))" if packed else ""
    struct_rs = "\n".join(f"    pub {nm}: {_rty(ty, n)}," for nm, ty, n in fields)
    head = ("//! Parser for one on-disk record.\n\n#[derive(Debug, Clone, PartialEq, Eq)]\n"
            f"pub struct Record {{\n{struct_rs}\n}}\n\n")
    stub = (head + "/// Size of one record in bytes, including any padding.\npub const SIZE: usize = 0; // TODO\n\n"
            "/// Parse the record at the start of `buf`. `None` if `buf` is shorter than `SIZE`.\n"
            "/// Bytes after the record are ignored.\n"
            "pub fn parse(buf: &[u8]) -> Option<Record> {\n    let _ = buf;\n    todo!()\n}\n")
    reads = []
    for nm, ty, n, off, sz in lay:
        sl = f"buf[{off}..{off + sz}].try_into().unwrap()"
        reads.append(f"        {nm}: {sl}," if ty == "bytes" else f"        {nm}: {ty}::from_{e}_bytes({sl}),")
    sol = (head + f"/// Size of one record in bytes, including any padding.\npub const SIZE: usize = {size};\n\n"
           "/// Parse the record at the start of `buf`. `None` if `buf` is shorter than `SIZE`.\n"
           "/// Bytes after the record are ignored.\n"
           "pub fn parse(buf: &[u8]) -> Option<Record> {\n    if buf.len() < SIZE {\n        return None;\n    }\n"
           "    Some(Record {\n" + "\n".join(reads) + "\n    })\n}\n")

    sample = bytes(rng.randrange(256) for _ in range(size))
    sv = _decode(sample, lay, endian)
    shown = "\n".join(f"- `{nm}` = {('[' + ', '.join(f'0x{x:02x}' for x in sv[nm]) + ']') if ty == 'bytes' else sv[nm]}"
                      for nm, ty, n in fields)
    tests = ["use recparse::{parse, Record, SIZE};\n", f"#[test]\nfn size_is_right() {{\n    assert_eq!(SIZE, {size});\n}}\n",
             f"#[test]\nfn sample_from_prompt() {{\n    let buf: [u8; {size}] = {list(sample)};\n"
             f"    assert_eq!(parse(&buf), Some({_lit(lay, sv)}));\n}}\n"]
    for i in range(4):
        extra = rng.randint(1, 9) if i == 3 else 0
        buf = bytes(rng.randrange(256) for _ in range(size + extra))
        tests.append(f"#[test]\nfn record_{i}() {{\n    let buf: [u8; {size + extra}] = {list(buf)};\n"
                     f"    assert_eq!(parse(&buf), Some({_lit(lay, _decode(buf, lay, endian))}));\n}}\n")
    tests.append(f"#[test]\nfn short_buffer_is_none() {{\n    let buf = [0xa5u8; {size}];\n"
                 f"    assert_eq!(parse(&buf[..{size - 1}]), None);\n    assert_eq!(parse(&[]), None);\n}}\n")
    names_t = ["size_is_right", "sample_from_prompt", "record_0", "record_1", "record_2", "record_3",
               "short_buffer_is_none"]

    prompt = (
        "A device firmware writes fixed-size records to disk straight from this C struct "
        f"(x86-64 System V ABI, multi-byte integers stored **{endian}-endian**):\n\n"
        f"```c\nstruct record {{\n{cdecl}\n}}{attr};\n```\n\n"
        + ("The struct is packed: there is no padding anywhere.\n\n" if packed else
           "The struct is NOT packed: the compiler inserted its usual alignment padding between fields "
           "and at the end. Padding bytes hold garbage and must be ignored.\n\n")
        + "Here is one record as dumped from a disk image:\n\n"
        f"```\n{hexdump(sample)}\n```\n\nIt decodes to:\n\n{shown}\n\n"
        "Finish `src/lib.rs`: set `SIZE` to the record size in bytes and implement `parse`. "
        "Keep the `Record` struct and the function signature as they are."
    )
    tid = f"struct-layout-{seed & 0xffffffff:08x}"
    return {
        "id": tid, "kind": "re", "title": "Parse a binary record from its C struct and a hexdump",
        "domains": ["rust", "reverse-engineering", "binary-layout"], "prompt": prompt,
        "editable": ["src/lib.rs"],
        "verify": {"type": "cargo_test", "timeout_s": 180, "expect_tests": names_t},
        "workspace": {"Cargo.toml": cargo_toml("recparse"), "src/lib.rs": stub},
        "hidden": {"overlay/tests/hidden.rs": "\n".join(tests)},
        "solution": {"src/lib.rs": sol},
        "source": {"origin": "generator", "family": "struct-layout", "seed": str(seed), "license": "CC0-1.0"},
    }

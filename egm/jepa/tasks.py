# SPDX-License-Identifier: GPL-3.0-or-later
"""Struct-recovery tasks: a cheap action with a real verifier and mixed outcomes.

A #[repr(C)] struct has k field types hidden. Offsets, size and alignment are known. The
model proposes the full type list; the verifier recomputes the layout under the real rules.
Same task family as Zebra's `scripts/egm/organ_demo.py`, kept here so the experiment needs
no organ server.
"""
import random
import re

TYPES = [("u8", 1, 1), ("u16", 2, 2), ("u32", 4, 4), ("u64", 8, 8),
         ("[u8;3]", 3, 1), ("[u8;5]", 5, 1), ("[u16;3]", 6, 2), ("[u32;3]", 12, 4)]
NAMES = [t[0] for t in TYPES]
BUCKETS = {"16-32B": (16, 32), "64-128B": (64, 128)}
HINTS = {
    "u8": ["flags", "kind", "version", "level", "mode", "state"],
    "u16": ["port", "year", "width", "height", "opcode", "checksum16"],
    "u32": ["pid", "crc32", "length", "uid", "ipv4_addr", "frame_no"],
    "u64": ["timestamp_ns", "inode", "file_offset", "user_id64", "nonce", "addr"],
    "[u8;3]": ["rgb", "color", "oui"],
    "[u8;5]": ["magic5", "short_code", "callsign"],
    "[u16;3]": ["date_ymd", "pos_xyz16", "rgb16"],
    "[u32;3]": ["vertex_xyz", "normal3", "ids3"],
}


def layout(types):
    off, max_a, offsets = 0, 1, []
    for t in types:
        _, size, a = TYPES[t]
        pad = (-off) % a
        offsets.append(off + pad)
        off += pad + size
        max_a = max(max_a, a)
    return dict(offsets=offsets, size=off + (-off) % max_a, align=max_a)


def _sample(rng, lo, hi):
    while True:
        target, types = rng.randint(lo, hi), []
        while True:
            types.append(rng.randrange(len(TYPES)))
            if layout(types)["size"] >= target:
                break
        if lo <= layout(types)["size"] <= hi:
            return types


def make_tasks(n, seed=0, ks=(1, 2, 3)):
    """n tasks, cycling through (size bucket, k hidden fields)."""
    rng = random.Random(seed)
    cells = [(b, k) for b in BUCKETS for k in ks]
    out = []
    for i in range(n):
        bname, k = cells[i % len(cells)]
        types = _sample(rng, *BUCKETS[bname])
        seen, names = {}, []
        for t in types:
            nm = rng.choice(HINTS[NAMES[t]])
            seen[nm] = seen.get(nm, 0) + 1
            names.append(nm if seen[nm] == 1 else f"{nm}_{seen[nm]}")
        out.append(dict(id=f"struct-{seed}-{i:04d}", bucket=bname, k=k, types=types, names=names,
                        layout=layout(types), hidden=sorted(rng.sample(range(len(types)), min(k, len(types))))))
    return out


def prompt(task):
    fields = "\n".join(
        f"    {task['names'][i]}: {'?' if i in task['hidden'] else NAMES[t]},  // offset {o}"
        for i, (t, o) in enumerate(zip(task["types"], task["layout"]["offsets"])))
    return (
        "A Rust struct with #[repr(C)] has some field types missing, marked ?. "
        "The offset of every field is known from debug info. Natural alignment: "
        "u8 1, u16 2, u32 4, u64 8; arrays align like their element. "
        f"Allowed types: {', '.join(NAMES)}.\n\n"
        f"#[repr(C)]  // size_of = {task['layout']['size']}, align_of = {task['layout']['align']}\n"
        f"struct S {{\n{fields}\n}}\n\n"
        "Fill in every ? so that all offsets, the size and the alignment come out exactly as shown, "
        "and pick the type the field's name suggests. "
        'Reply with only JSON: {"types": [the type of every field, in order]}')


def parse(text, task):
    """The proposed full type list, or None when the reply cannot be read as one."""
    m = re.search(r"\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]", text.replace("\n", " "))
    got = [g.replace(" ", "") for g in re.findall(r'"([^"]+)"', m.group(0))] if m else []
    out = list(task["types"])
    for j, i in enumerate(task["hidden"]):
        name = got[i] if len(got) == len(out) else (got[j] if len(got) == len(task["hidden"]) else None)
        if name not in NAMES:
            return None
        out[i] = NAMES.index(name)
    return out


def verify(text, task):
    """(level, message). Level 0 unreadable, 1 wrong layout, 2 layout reproduced, 3 also the original types.

    The message is what a verifier would print; it is the observed outcome the world model
    learns to predict the latent of.
    """
    types = parse(text, task)
    if types is None:
        return 0, "FAIL: the reply is not a list of allowed types."
    got, want = layout(types), task["layout"]
    if got != want:
        for i, (a, b) in enumerate(zip(got["offsets"], want["offsets"])):
            if a != b:
                return 1, f"FAIL: field {task['names'][i]} lands at offset {a}, expected {b}."
        return 1, f"FAIL: size {got['size']} align {got['align']}, expected size {want['size']} align {want['align']}."
    return (3 if types == task["types"] else 2), "PASS: offsets, size and alignment all match."

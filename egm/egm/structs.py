"""Ground-truth C struct layout rules and the dataset sampler.

A struct is a list of field-type ids plus a repr id.  The label for each field
is the *padding inserted before it* (0..7); struct-level labels are the tail
padding (0..7) and log2 of the struct alignment (0..3).  Absolute offsets and
the total size follow from those by a deterministic prefix sum, so
"every label right" <=> "every offset, the size and the alignment right".

Parametrising by padding (not absolute offset) is deliberate and applies to
every model in the benchmark: an absolute-offset classifier can never emit an
offset it has not seen, which would make size generalisation impossible by
construction for all of them.
"""
from __future__ import annotations

import numpy as np

# (name, size, natural alignment)
TYPES = [
    ("u8", 1, 1),
    ("u16", 2, 2),
    ("u32", 4, 4),
    ("u64", 8, 8),
    ("[u8;3]", 3, 1),
    ("[u8;5]", 5, 1),
    ("[u16;3]", 6, 2),
    ("[u32;3]", 12, 4),
]
N_TYPES = len(TYPES)
SIZES = np.array([t[1] for t in TYPES])
ALIGNS = np.array([t[2] for t in TYPES])

# repr id -> alignment cap.  #[repr(C)] = no cap, #[repr(packed)] = 1,
# #[repr(packed(2))] = 2.
REPRS = ["C", "packed", "packed(2)"]
ALIGN_CAP = [8, 1, 2]
N_REPRS = len(REPRS)

N_PAD = 8  # padding classes 0..7
N_ALIGN = 4  # struct alignment classes 1,2,4,8


def layout(types, repr_id=0):
    """Return dict(offsets, pads, tail, size, align) for a field-type list."""
    cap = ALIGN_CAP[repr_id]
    off, max_a = 0, 1
    offsets, pads = [], []
    for t in types:
        a = min(int(ALIGNS[t]), cap)
        pad = (-off) % a
        pads.append(pad)
        offsets.append(off + pad)
        off += pad + int(SIZES[t])
        max_a = max(max_a, a)
    tail = (-off) % max_a
    return dict(offsets=offsets, pads=pads, tail=tail, size=off + tail, align=max_a)


def offsets_from_pads(types, pads, tail):
    """Deterministic decoder: predicted paddings -> (offsets, size)."""
    off, offsets = 0, []
    for t, p in zip(types, pads):
        offsets.append(off + int(p))
        off += int(p) + int(SIZES[t])
    return offsets, off + int(tail)


def sample_struct(rng, lo, hi, repr_id=0, max_tries=1000):
    """Sample a struct whose total size (under repr_id) lies in [lo, hi] bytes.

    Fields are appended iid-uniformly until the size first reaches a target
    drawn uniformly from [lo, hi]; overshoots past hi are rejected.
    """
    for _ in range(max_tries):
        target = int(rng.integers(lo, hi + 1))
        types = []
        while True:
            types.append(int(rng.integers(N_TYPES)))
            size = layout(types, repr_id)["size"]
            if size >= target:
                break
        if lo <= size <= hi:
            return types
    raise RuntimeError("could not sample struct")


def make_batch(rng, n, lo, hi, reprs=(0,), t_max=None):
    """Sample n structs and return padded integer arrays.

    x     [n, T]  field type ids (0 where masked)
    mask  [n, T]  1.0 for real fields
    pads  [n, T]  padding-before-field labels
    tail  [n]     tail padding label
    align [n]     log2(struct alignment) label
    rep   [n]     repr id
    nf    [n]     number of fields
    """
    structs, reps = [], []
    for _ in range(n):
        r = int(reprs[int(rng.integers(len(reprs)))])
        structs.append(sample_struct(rng, lo, hi, r))
        reps.append(r)
    T = t_max or max(len(s) for s in structs)
    x = np.zeros((n, T), dtype=np.int64)
    mask = np.zeros((n, T), dtype=np.float32)
    pads = np.zeros((n, T), dtype=np.int64)
    tail = np.zeros(n, dtype=np.int64)
    align = np.zeros(n, dtype=np.int64)
    nf = np.zeros(n, dtype=np.int64)
    for i, (s, r) in enumerate(zip(structs, reps)):
        L = layout(s, r)
        k = len(s)
        x[i, :k] = s
        mask[i, :k] = 1.0
        pads[i, :k] = L["pads"]
        tail[i] = L["tail"]
        align[i] = int(np.log2(L["align"]))
        nf[i] = k
    return dict(x=x, mask=mask, pads=pads, tail=tail, align=align,
                rep=np.array(reps, dtype=np.int64), nf=nf)


def score(batch, pad_pred, tail_pred, align_pred):
    """pad_pred [n,T] ints, tail_pred [n], align_pred [n] -> metrics dict."""
    m = batch["mask"] > 0
    pad_ok = (pad_pred == batch["pads"]) | ~m
    field_acc = float(((pad_pred == batch["pads"]) & m).sum() / m.sum())
    struct_ok = pad_ok.all(1) & (tail_pred == batch["tail"]) & (align_pred == batch["align"])
    return dict(
        field_pad_acc=field_acc,
        tail_acc=float((tail_pred == batch["tail"]).mean()),
        align_acc=float((align_pred == batch["align"]).mean()),
        struct_exact=float(struct_ok.mean()),
    )

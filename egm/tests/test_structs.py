"""The layout rules must agree with a real C ABI (via ctypes)."""
import ctypes
import sys

import numpy as np

from egm.structs import ALIGN_CAP, N_REPRS, N_TYPES, layout, offsets_from_pads, sample_struct

CT = [
    ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint64,
    ctypes.c_uint8 * 3, ctypes.c_uint8 * 5, ctypes.c_uint16 * 3, ctypes.c_uint32 * 3,
]


def ctypes_layout(types, repr_id):
    ns = {"_fields_": [(f"f{i}", CT[t]) for i, t in enumerate(types)]}
    if repr_id != 0:
        ns["_pack_"] = ALIGN_CAP[repr_id]
        if sys.version_info >= (3, 14):
            ns["_layout_"] = "ms"
    S = type("S", (ctypes.Structure,), ns)
    offs = [getattr(S, f"f{i}").offset for i in range(len(types))]
    return offs, ctypes.sizeof(S), ctypes.alignment(S)


def test_layout_matches_ctypes():
    assert len(CT) == N_TYPES
    rng = np.random.default_rng(0)
    for repr_id in range(N_REPRS):
        for lo, hi in [(16, 32), (64, 128)]:
            for _ in range(300):
                types = sample_struct(rng, lo, hi, repr_id)
                L = layout(types, repr_id)
                offs, size, align = ctypes_layout(types, repr_id)
                assert L["offsets"] == offs
                assert L["size"] == size and lo <= size <= hi
                assert L["align"] == align
                assert offsets_from_pads(types, L["pads"], L["tail"]) == (offs, size)

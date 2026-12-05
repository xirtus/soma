import ctypes

import numpy as np

from egm.nested import depth, layout_nested, sample_nested
from tests.test_structs import CT


def _ct(items):
    fields = [(f"f{i}", _ct(it) if isinstance(it, list) else CT[it]) for i, it in enumerate(items)]
    return type("S", (ctypes.Structure,), {"_fields_": fields})


def _check(items, L):
    S = _ct(items)
    off, kids = 0, iter(L["children"])
    for i, (it, pad) in enumerate(zip(items, L["pads"])):
        off += pad
        assert getattr(S, f"f{i}").offset == off
        if isinstance(it, list):
            c = next(kids)
            _check(it, c)
            off += c["size"]
        else:
            off += ctypes.sizeof(CT[it])
    assert ctypes.sizeof(S) == L["size"] and ctypes.alignment(S) == L["align"]


def test_nested_layout_matches_ctypes():
    rng = np.random.default_rng(0)
    for kw in [dict(lo=16, hi=48, max_depth=1), dict(lo=64, hi=128, max_depth=1),
               dict(lo=64, hi=128, max_depth=2, exact_depth=2)]:
        for _ in range(200):
            items = sample_nested(rng, **kw)
            assert depth(items) <= kw["max_depth"]
            _check(items, layout_nested(items))

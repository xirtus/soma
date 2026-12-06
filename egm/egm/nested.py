"""Nested #[repr(C)] structs: the layout problem as a tree instead of a chain.

A struct is a list of items; an item is a leaf type id (int) or a nested
struct (list).  A nested struct is laid out on its own, then placed in its
parent like a field whose size and alignment are the inner struct's.  So the
padding before a nested struct depends on what is *inside* it.
"""
from __future__ import annotations

import numpy as np

from .structs import ALIGNS, N_TYPES, SIZES


def layout_nested(items):
    """-> dict(pads, tail, size, align, children=[layout of each nested item, in order])."""
    off, max_a, pads, children = 0, 1, [], []
    for it in items:
        if isinstance(it, list):
            c = layout_nested(it)
            children.append(c)
            size, a = c["size"], c["align"]
        else:
            size, a = int(SIZES[it]), int(ALIGNS[it])
        pad = (-off) % a
        pads.append(pad)
        off += pad + size
        max_a = max(max_a, a)
    tail = (-off) % max_a
    return dict(pads=pads, tail=tail, size=off + tail, align=max_a, children=children)


def depth(items):
    """0 for a flat struct, 1 if it contains a nested struct, ..."""
    return max((1 + depth(i) for i in items if isinstance(i, list)), default=0)


def _child(rng, max_depth, p_nest):
    return [(_child(rng, max_depth - 1, p_nest) if max_depth > 0 and rng.random() < p_nest
             else int(rng.integers(N_TYPES))) for _ in range(int(rng.integers(1, 5)))]


def sample_nested(rng, lo, hi, max_depth=1, exact_depth=None, p_nest=0.3):
    """Outer struct of total size in [lo, hi]; nested structs have 1-4 items."""
    while True:
        target = int(rng.integers(lo, hi + 1))
        items = []
        while True:
            items.append(_child(rng, max_depth - 1, p_nest) if max_depth > 0 and rng.random() < p_nest
                         else int(rng.integers(N_TYPES)))
            size = layout_nested(items)["size"]
            if size >= target:
                break
        if lo <= size <= hi and (exact_depth is None or depth(items) == exact_depth):
            return items

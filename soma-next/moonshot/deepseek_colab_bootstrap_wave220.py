#!/usr/bin/env python3
"""Prepare a fresh deepseek-gpu-rsi Colab VM for Wave 220.

This is CPU-only and idempotent. It restores the 3B C99 reference cartridge
from the v3.1 cascade so load_or_build_3b_cache can define its target layer
keys on a fresh VM's empty /tmp.
"""
from __future__ import annotations

import io
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/content")
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402


CASCADE = Path(os.environ.get("SOMA_BOOTSTRAP_CASCADE", "/tmp/soma_v31_31skill.soma_cascade"))
TARGET = Path(os.environ.get("SOMA_BOOTSTRAP_TARGET", "/tmp/rsi-c99-gen1-r4.soma_cart"))


def unpack_tcart(entry_name: str) -> dict:
    with tarfile.open(CASCADE, "r:gz") as tf:
        raw_bytes = tf.extractfile(entry_name).read()
    payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    out = {}
    for k_str, items_ab in payload.items():
        layer_s, proj = k_str.split(":")
        mats = []
        for shape, sc, packed in items_ab:
            numel = 1
            for d in shape:
                numel *= d
            arr = torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy())
            codes = torch.stack(
                [arr & 3, (arr >> 2) & 3, (arr >> 4) & 3, (arr >> 6) & 3], dim=1
            ).reshape(-1)[:numel]
            vals = torch.zeros(numel, dtype=torch.float32)
            vals[codes == 1] = -float(sc)
            vals[codes == 2] = float(sc)
            mats.append(vals.reshape(shape))
        out[(int(layer_s), proj)] = (mats[0], mats[1])
    return out


def main() -> None:
    assert CASCADE.exists(), f"Missing cascade: {CASCADE}"
    if TARGET.exists() and TARGET.stat().st_size == 127408:
        print(f"BOOTSTRAP_OK existing {TARGET} ({TARGET.stat().st_size} bytes)")
        return
    cart = unpack_tcart("3b_c99.tcart")
    nb, crc = pack_soma_cart(cart, str(TARGET))
    print(f"BOOTSTRAP_OK restored {TARGET} ({nb} bytes, CRC32=0x{crc:08X}, entries={len(cart)})")


if __name__ == "__main__":
    main()

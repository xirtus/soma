"""CPU geometry check for MB-001. No model inference or spine requantization."""
import json
import struct
import zlib
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FILES = {
    "rust": "p9_1_14b_to_3b_rustc_r8.soma_cart",
    "voice": "voice-physicist-14b.soma_cart",
    "math_r4": "math-physicist-14b-r4.soma_cart",
}


def unpack(name, expected):
    data = (ROOT / FILES[name]).read_bytes()
    crc = zlib.crc32(data[:-4])
    assert data[:8] == b"SOMA4BC1" and len(data) == expected["bytes"]
    assert crc == int(expected["crc32"], 16) == int.from_bytes(data[-4:], "little")
    offset = 12
    cart = {}
    for _ in range(struct.unpack_from("<I", data, 8)[0]):
        layer, proj, _, rows, cols, rank = struct.unpack_from("<HBBIII", data, offset)
        offset += 16
        factors = []
        for width in (rows, cols):
            assert width % 2 == 0
            meta = np.frombuffer(data, "<f4", rank * 2, offset).reshape(rank, 2).astype(float)
            offset += rank * 8
            packed = np.frombuffer(data, "u1", rank * width // 2, offset)
            offset += packed.size
            codes = np.stack((packed & 15, packed >> 4), axis=1).reshape(rank, width)
            factors.append(meta[:, :1] + codes * meta[:, 1:])
        cart[layer, proj] = factors[0].T, factors[1]
    assert offset == len(data) - 4
    print(name, len(data), hex(crc), len(cart), "blocks")
    return cart


def energy(a, b):
    # Frobenius norm squared of A @ B without materializing the dense update.
    return np.sum((a.T @ a) * (b @ b.T))


def main():
    report = json.loads((ROOT / "mb001_3domain_polymath_results.json").read_text())
    carts = {n: unpack(n, report["cartridges"][n]) for n in FILES}
    keys = carts["rust"].keys()
    assert all(c.keys() == keys for c in carts.values())
    print("Layer | % of total Voice energy removed by Rust-first projection")
    total = sum(energy(a, b) for a, b in carts["voice"].values())
    for layer in sorted({k[0] for k in keys}):
        removed = 0.0
        for key in keys:
            if key[0] == layer:
                q, _ = np.linalg.qr(carts["rust"][key][1].T)
                a, b = carts["voice"][key]
                removed += energy(a, b @ q)
                # Check factor-space projection against the dense formula on a row sample.
                dense = a[:16] @ b
                projected = a[:16] @ (b - (b @ q) @ q.T)
                np.testing.assert_allclose(projected, dense - (dense @ q) @ q.T, atol=1e-12)
        print(layer, round(100 * removed / total, 4))
    print("Order | % of original squared update norm removed for each successive cart")
    for order in permutations(carts):
        totals = np.zeros(3)
        losses = np.zeros(3)
        for key in keys:
            q = np.empty((carts["rust"][key][1].shape[1], 0))
            for i, name in enumerate(order):
                a, b = carts[name][key]
                totals[i] += energy(a, b)
                losses[i] += energy(a, b @ q)
                residual = b.T - q @ (q.T @ b.T)
                basis, r = np.linalg.qr(residual)
                assert np.linalg.matrix_rank(r) == len(r)
                q = np.column_stack((q, basis))
            assert np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-9)
        print(" ".join(order), np.round(100 * losses / totals, 4))


if __name__ == "__main__":
    main()

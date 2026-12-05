# SPDX-License-Identifier: Apache-2.0
"""BLAKE3 hashes in the shared contract's `blake3:<hex>` form."""
import json

try:
    import blake3 as _b3
except ImportError as e:  # pragma: no cover
    raise SystemExit("soma evals need the blake3 package: pip install blake3") from e


def hash_bytes(b: bytes) -> str:
    return "blake3:" + _b3.blake3(b).hexdigest()


def hash_json(obj) -> str:
    """Hash of plain JSON made of strings, ints, lists and dicts (sorted keys, no spaces)."""
    return hash_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())

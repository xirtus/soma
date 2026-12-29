# SPDX-License-Identifier: Apache-2.0
"""BLAKE3 hashes in the shared contract's `blake3:<hex>` form."""
import json
from pathlib import Path

try:
    import blake3 as _b3
except ImportError as e:  # pragma: no cover
    raise SystemExit("soma evals need the blake3 package: pip install blake3") from e


def hash_bytes(b: bytes) -> str:
    return "blake3:" + _b3.blake3(b).hexdigest()


def hash_json(obj) -> str:
    """Hash of plain JSON made of strings, ints, lists and dicts (sorted keys, no spaces)."""
    return hash_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def code_digest() -> str:
    """Hash of the runner/verifier/prompt implementation, so reports bind the code that scored them."""
    base = Path(__file__).resolve().parent
    files = sorted(
        [p for p in base.glob("*.py")] + [p for p in base.glob("confine*")] + [p for p in (base / "families").glob("*.py")],
        key=lambda p: p.relative_to(base).as_posix(),
    )
    return hash_json({p.relative_to(base).as_posix(): hash_bytes(p.read_bytes()) for p in files})

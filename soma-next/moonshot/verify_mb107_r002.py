"""Recheck the sealed MB107 r002 run with bounded cross-platform float tolerance."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import experiment_mb107_r002_pairs as run


def compare(recorded, recomputed, path=()):
    if type(recorded) is not type(recomputed):
        raise ValueError(f"summary type change at {path}")
    if isinstance(recorded, dict):
        if recorded.keys() != recomputed.keys():
            raise ValueError(f"summary keys changed at {path}")
        for name in recorded:
            compare(recorded[name], recomputed[name], (*path, name))
    elif isinstance(recorded, float) and path[0] == "drift":
        if not math.isfinite(recorded) or not math.isclose(recorded, recomputed, abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError(f"summary drift changed at {path}")
    elif recorded != recomputed:
        raise ValueError(f"summary value changed at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    evidence = json.loads(raw)
    recomputed = run.summarize(evidence)
    compare(evidence["summary"], recomputed)
    # Call every original fixture and row check. Replace the in-memory
    # aggregate only after independently checking it above.
    run.verify(dict(evidence, summary=recomputed))
    if args.input.resolve() == args.out.resolve():
        raise ValueError("refusing to overwrite run evidence")
    args.out.write_text(json.dumps(dict(summary=recomputed,
        input_sha256=hashlib.sha256(raw).hexdigest(),
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        float_tolerance=dict(abs=1e-12, rel=1e-12, section="drift")), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

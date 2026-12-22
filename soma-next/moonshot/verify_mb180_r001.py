"""Recheck MB180 r001 across JSON key-order differences."""
import argparse
import hashlib
import json
from pathlib import Path

import experiment_mb180_r001_runbook as original


def normalize(summary):
    # This list describes a set of regression traces. The worker originally
    # derived its order from a dict which is sorted on disk.
    return dict(summary, regressions=sorted(summary["regressions"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    data = json.loads(raw)
    derived = original.summarize(data["records"])
    if normalize(derived) != normalize(data["summary"]):
        raise ValueError("summary differs beyond regression trace order")
    verified = original.verify(dict(data, summary=derived))
    if args.out.resolve() == args.input.resolve():
        raise ValueError("refusing to replace sealed evidence")
    report = dict(summary=normalize(verified), input_sha256=hashlib.sha256(raw).hexdigest(),
                  verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("PASS reconstructed all trace decisions, regressions:", report["summary"]["regressions"])


if __name__ == "__main__":
    main()

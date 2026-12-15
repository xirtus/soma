#!/usr/bin/env python3
"""Publish an M-S1 atlas to a local SpanArchive and soma-hub outbox.

The real soma-hub is a craft-verification service and the network hub is not
available to this run. This command writes the same content-addressed evidence
locally: one BLAKE3-verified span per atlas record plus a hub outbox containing
the records, confusion matrix, and signed receipt. It is ready to upload when a
hub credential is available; no network call is made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys

try:
    import blake3
except ImportError as exc:  # pragma: no cover - the venv used for tests has it
    raise SystemExit("blake3 is required for SpanArchive publication") from exc


def _json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas-records", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--confusion", required=True)
    ap.add_argument("--feature-summary", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)
    spans = out / "span_archive" / "spans"
    hub = out / "soma-hub-outbox"
    spans.mkdir(parents=True, exist_ok=True)
    hub.mkdir(parents=True, exist_ok=True)
    index = []
    seen = set()
    records = 0
    for line in pathlib.Path(args.atlas_records).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        records += 1
        payload = _json_bytes(rec)
        h = blake3.blake3(payload).hexdigest()
        span_hash = "blake3:" + h
        fp = spans / (h + ".span")
        if h not in seen:
            fp.write_bytes(payload)
            seen.add(h)
        index.append({
            "span_hash": span_hash,
            "domain": rec.get("domain") or "unknown",
            "entity": "|".join(str(rec.get(k, "")) for k in
                               ("model", "task_id", "layer", "token_type")),
            "attribute": "ms1.atlas.feature",
            "byte_len": len(payload),
            "source_origin": "|".join(str(rec.get(k, "")) for k in
                                      ("model", "model_revision", "run_id")),
            "span_file": h + ".span",
            "reality_verifier": rec.get("reality_verifier"),
            "verdict": rec.get("verdict"),
            "failure": rec.get("failure"),
        })
    index_path = spans / "index.jsonl"
    with index_path.open("w") as f:
        for row in index:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    for src in (args.atlas_records, args.receipt, args.confusion, args.feature_summary):
        shutil.copy2(src, hub / pathlib.Path(src).name)
    manifest = {
        "schema": "soma.ms1.hub-outbox/0.1",
        "records": records,
        "unique_spans": len(seen),
        "span_archive_index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(hub.iterdir()) if p.is_file()
        },
        "note": "No network soma-hub upload was performed; this is the verified local outbox.",
    }
    (hub / "outbox_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"records": records, "unique_spans": len(seen),
                      "span_archive": str(spans), "soma_hub_outbox": str(hub)}, indent=2))


if __name__ == "__main__":
    main()

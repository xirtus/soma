#!/usr/bin/env python3
"""Build M-S2 power-rerun rows from the sealed 061 Qwen2.5 panel.

The 061 panel is 24 tasks x two matched prompt arms (focus, repair).  This
script writes the exact prompt/output rows and sealed labels without touching
the model or the test oracle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-fresh-dir", required=True)
    ap.add_argument("--result-json", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    tf = pathlib.Path(args.trace_fresh_dir)
    sys.path.insert(0, str(tf))
    import trace_fresh_worker as w  # noqa: PLC0415

    public = json.loads((tf / "public.json").read_text())
    details = json.loads((tf / "061-mb181-trace-fresh14.json").read_text())["details"]
    result = json.loads(pathlib.Path(args.result_json).read_text())
    samples = {}
    for batch in result["batches"]:
        for sample in batch["samples"]:
            samples[(sample["id"], batch["arm"])] = sample
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    requests = []
    verdicts = []
    train_records = []
    heldout_records = []
    for row in public:
        tid = row["id"]
        info = details[tid]
        domain = info["domain"]
        for arm in ("focus", "repair"):
            sample = samples[(tid, arm)]
            split = "heldout" if domain == "stage" else "public"
            rid = f"{tid}:{arm}"
            requests.append({
                "id": rid, "task_id": tid, "arm": arm, "split": split,
                "domain": domain, "role": info.get("role"),
                "messages": w.messages(row, arm),
                "output_ids": sample["ids"], "output_text": sample["text"],
                "expected_prompt_tokens": sample["input_tokens"],
                "source_result": "061-mb181-trace-fresh14",
            })
            verdicts.append({
                "model": "Qwen2.5-Coder-14B-Instruct", "id": rid,
                "task_id": tid, "arm": arm, "split": split,
                "pass": bool(info[arm]["passed"]),
                "source": "sealed 061 local scorer result",
            })
            (train_records if split == "public" else heldout_records).append(rid)
    (out / "requests.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in requests)
    )
    (out / "verdicts.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in verdicts)
    )
    def sha(path: pathlib.Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "schema": "soma.ms2.power061.split/0.1",
        "source": "trace_fresh 061 fresh panel, both matched arms",
        "public": {
            "count": len(train_records),
            "task_ids": sorted({x.split(":")[0] for x in train_records}),
            "records": len(train_records),
            "domains": sorted({r["domain"] for r in requests if r["split"] == "public"}),
        },
        "heldout": {
            "count": len(heldout_records),
            "task_ids": sorted({x.split(":")[0] for x in heldout_records}),
            "records": len(heldout_records),
            "domains": ["stage"],
            "note": "held out entire stage domain before fitting",
        },
        "source_files": {
            "public.json": sha(tf / "public.json"),
            "061 result (soma-next)": sha(pathlib.Path(args.result_json)),
            "061 result (trace_fresh)": sha(tf / "061-mb181-trace-fresh14.json"),
        },
        "label_source": "sealed 061 local scorer result; outputs not regenerated",
        "seed": 0,
    }
    (out / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({"requests": len(requests), "verdicts": len(verdicts),
                      "public_records": len(train_records),
                      "heldout_records": len(heldout_records)}, indent=2))


if __name__ == "__main__":
    main()

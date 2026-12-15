#!/usr/bin/env python3
"""M-S1 Spine Error Atlas: prepare requests, verify model replies, and build the atlas.

The remote GPU half lives in ``ms1_generate.py``. This local half uses the
repo's real Rust/cargo verifier (``soma_evals.verify``) and the same prompt
format as every other Soma eval. It writes machine-readable atlas records,
confusion matrices, and a signed KEEP/KILL receipt.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import math
import pathlib
import sys
import time
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from soma_evals import patch, prompt, verify  # noqa: E402
from soma_evals.task import load_suite, suite_digest  # noqa: E402


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _family(task) -> str:
    if task.id.startswith("struct-layout"):
        return "struct-layout"
    if task.id.startswith("frame"):
        return "frame"
    return "sexos"


def _domain(task) -> str:
    if task.id.startswith("struct-layout"):
        return "binary-layout"
    if task.id.startswith("frame"):
        return "protocols"
    return "sexos"


def _write_json(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def cmd_prepare(args) -> None:
    public = load_suite(pathlib.Path(args.public_dir))
    heldout = load_suite(pathlib.Path(args.heldout_dir))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, tasks in (("public", public), ("heldout", heldout)):
        for task in sorted(tasks, key=lambda t: t.id):
            messages = prompt.build_messages(task)
            rows.append({
                "id": task.id,
                "split": split,
                "family": _family(task),
                "domain": _domain(task),
                "kind": task.kind,
                "task_domains": list(task.domains),
                "messages": messages,
                "messages_sha256": _sha_bytes(_canonical_bytes(messages)),
            })
    with out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "schema": "soma.ms1.split-manifest/0.1",
        "created_utc": _now(),
        "public": {
            "dir": str(pathlib.Path(args.public_dir).resolve()),
            "count": len(public),
            "suite_hash": suite_digest(public),
            "task_ids": sorted(t.id for t in public),
        },
        "heldout": {
            "dir": str(pathlib.Path(args.heldout_dir).resolve()),
            "count": len(heldout),
            "suite_hash": suite_digest(heldout),
            "task_ids": sorted(t.id for t in heldout),
            "frozen_note": "Locally generated frozen split; not used for any atlas threshold fitting.",
        },
        "requests_sha256": _sha_bytes(out.read_bytes()),
        "seed": args.seed,
    }
    _write_json(pathlib.Path(args.manifest), manifest)
    print(json.dumps({"rows": len(rows), "manifest": str(pathlib.Path(args.manifest).resolve())}, indent=2))


def _load_tasks(public_dir: str, heldout_dir: str):
    tasks = {}
    for d in (public_dir, heldout_dir):
        for task in load_suite(pathlib.Path(d)):
            tasks[task.id] = task
    return tasks


def _verify_one(task, rec, sandbox_cmd):
    start = time.monotonic()
    result = {
        "id": rec["id"],
        "model": rec.get("model"),
        "split": rec.get("split"),
        "output_text_sha256": _sha_bytes(rec.get("output_text", "").encode()),
        "pass": False,
        "failure": "no_patch",
        "reality_verifier": "cargo_test",
    }
    if not rec.get("output_text", "").strip():
        result["verify_s"] = round(time.monotonic() - start, 3)
        return result
    files = {rel: (task.workspace / rel).read_text() for rel in task.editable}
    try:
        new_files = patch.parse_reply(rec["output_text"], files)
    except patch.PatchError as exc:
        result["failure"] = exc.kind
        result["verify_s"] = round(time.monotonic() - start, 3)
        return result
    except Exception as exc:  # noqa: BLE001 - record an explicit oracle error
        result["failure"] = "verify_error"
        result["verify_error"] = str(exc)[:300]
        result["verify_s"] = round(time.monotonic() - start, 3)
        return result
    try:
        verdict = verify.verify(task, new_files, sandbox_cmd=sandbox_cmd)
    except Exception as exc:  # noqa: BLE001
        result["failure"] = "verify_error"
        result["verify_error"] = str(exc)[:300]
    else:
        result["pass"] = bool(verdict["pass"])
        result["failure"] = None if result["pass"] else verdict["failure"]
        result["tests_ok"] = len(verdict.get("tests_ok", []))
    result["verify_s"] = round(time.monotonic() - start, 3)
    return result


def cmd_verify(args) -> None:
    tasks = _load_tasks(args.public_dir, args.heldout_dir)
    sandbox = verify.sandbox(args.sandbox)
    recs = []
    with open(args.generations) as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                x = json.loads(line)
                done.add((x.get("model"), x.get("id")))
    todo = [r for r in recs if (r.get("model"), r["id"]) not in done and r["id"] in tasks]
    results = []
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(_verify_one, tasks[r["id"]], r, sandbox["cmd"]): r for r in todo}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            x = fut.result()
            results.append(x)
            if i % 4 == 0 or i == len(todo):
                print(f"VERIFIED {i}/{len(todo)}", flush=True)
    with out.open("a") as f:
        for x in results:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
        f.flush()
    print(json.dumps({"verified": len(results), "out": str(out), "sandbox": sandbox}, indent=2))


def _quantile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    pos = q * (len(values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1 - frac) + values[hi] * frac


def _task_risk(rec):
    feats = rec.get("features") or []
    total = sum(int(f.get("token_count", 0)) for f in feats)
    if total == 0:
        return None
    return sum(float(f["mean_jsd"]) * int(f["token_count"]) for f in feats) / total


def _confusion(pairs):
    tp = sum(1 for flag, fail in pairs if flag and fail)
    fp = sum(1 for flag, fail in pairs if flag and not fail)
    fn = sum(1 for flag, fail in pairs if not flag and fail)
    tn = sum(1 for flag, fail in pairs if not flag and not fail)
    base = (tp + fn) / len(pairs) if pairs else None
    flagged = tp / (tp + fp) if tp + fp else None
    ratio = flagged / base if base not in (None, 0) and flagged is not None else None
    return {
        "n": len(pairs),
        "flagged": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "base_failure_rate": base,
        "flagged_failure_rate": flagged,
        "ratio": ratio,
        "flagged_failures": tp,
    }


def _sign(receipt, key_file):
    if not key_file:
        receipt["signature"] = None
        return receipt
    try:
        import soma_contract as sc
    except ImportError as exc:
        raise SystemExit("soma_contract is required to sign --private-key-file receipt") from exc
    key = pathlib.Path(key_file).read_text().strip()
    signed = sc.sign(receipt, key)
    sc.verify_signature(signed)
    return signed


def cmd_atlas(args) -> None:
    outdir = pathlib.Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(pathlib.Path(args.manifest).read_text())
    generations = []
    with open(args.generations) as f:
        for line in f:
            if line.strip():
                generations.append(json.loads(line))
    verdicts = {}
    with open(args.verdicts) as f:
        for line in f:
            if line.strip():
                v = json.loads(line)
                verdicts[(v.get("model"), v["id"])] = v
    by_model = defaultdict(list)
    for r in generations:
        by_model[r["model"]].append(r)
    records = []
    model_results = {}
    all_heldout_pairs = []
    for model, recs in sorted(by_model.items()):
        per_split = defaultdict(list)
        for r in recs:
            v = verdicts.get((model, r["id"]))
            if v is None:
                continue
            fail = not v["pass"]
            risk = _task_risk(r)
            prompt_bytes = len(r.get("output_text", "").encode())
            for feat in r.get("features") or []:
                records.append({
                    "schema": "soma.ms1.atlas-record/0.1",
                    "run_id": args.run_id,
                    "model": model,
                    "model_revision": r.get("model_revision"),
                    "split": r.get("split"),
                    "task_id": r["id"],
                    "domain": r.get("domain"),
                    "family": r.get("family"),
                    "kind": r.get("kind"),
                    "layer": feat["layer"],
                    "token_type": feat["token_type"],
                    "token_count": feat["token_count"],
                    "mean_jsd": feat["mean_jsd"],
                    "max_jsd": feat["max_jsd"],
                    "p90_jsd": feat["p90_jsd"],
                    "task_risk": risk,
                    "reality_verifier": "cargo_test",
                    "verdict": "FAIL" if fail else "PASS",
                    "failure": v.get("failure"),
                })
            per_split[r.get("split")].append({"id": r["id"], "risk": risk, "fail": fail,
                                             "domain": r.get("domain"), "family": r.get("family"),
                                             "kind": r.get("kind"), "output_text": r.get("output_text", ""),
                                             "prompt_bytes": prompt_bytes})
        model_results[model] = {}
        for split, rows in per_split.items():
            risks = [x["risk"] for x in rows]
            model_results[model][split] = {
                "n": len(rows),
                "mean_risk": (sum(x for x in risks if x is not None) / max(1, sum(1 for x in risks if x is not None))),
                "base_failure_rate": (sum(1 for x in rows if x["fail"]) / len(rows)) if rows else None,
                "rows": rows,
            }
        # Pre-declared unsupervised flag rule: public calibration threshold at the
        # 75th percentile of task risk; heldout is never used to pick the threshold.
        pub = model_results[model].get("public", {}).get("rows", [])
        threshold = _quantile([x["risk"] for x in pub], args.flag_quantile)
        model_results[model]["threshold"] = threshold
        for split, rows in per_split.items():
            pairs = []
            for x in rows:
                flag = threshold is not None and x["risk"] is not None and x["risk"] >= threshold
                pairs.append((flag, x["fail"]))
            model_results[model][f"{split}_confusion"] = _confusion(pairs)
            if split == "heldout":
                all_heldout_pairs.extend(pairs)
        model_results[model]["heldout_gate"] = (
            "KEEP" if model_results[model].get("heldout_confusion", {}).get("ratio") is not None
            and model_results[model]["heldout_confusion"]["ratio"] >= 3.0
            and model_results[model]["heldout_confusion"]["flagged"] > 0
            else "KILL"
        )
        # Strip bulky rows from the public summary, retain hashes-only audit rows.
        for split in list(per_split):
            rows = model_results[model][split].pop("rows", [])
            model_results[model][split]["task_ids"] = [x["id"] for x in rows]
            model_results[model][split]["failure_count"] = sum(1 for x in rows if x["fail"])
            model_results[model][split]["output_bytes"] = sum(x["prompt_bytes"] for x in rows)
    combined = _confusion(all_heldout_pairs)
    model_results["_combined"] = {
        "heldout_confusion": combined,
        "heldout_gate": "KEEP" if combined["ratio"] is not None and combined["ratio"] >= 3.0 and combined["flagged"] > 0 else "KILL",
    }
    gate = "KEEP" if all(v.get("heldout_gate") == "KEEP" for k, v in model_results.items() if k != "_combined") else "KILL"
    records_path = outdir / "atlas_records.jsonl"
    with records_path.open("w") as f:
        for x in records:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    confusion = {k: {kk: vv for kk, vv in v.items() if kk in ("heldout_confusion", "public_confusion", "threshold")} for k, v in model_results.items()}
    _write_json(outdir / "confusion_matrix.json", confusion)
    _write_json(outdir / "feature_summary.json", model_results)
    total_output_bytes = sum(len(r.get("output_text", "").encode()) for r in generations)
    total_output_tokens = sum(int(r.get("generated_tokens", 0)) for r in generations)
    total_gen_s = sum(float(r.get("generated_s", 0)) + float(r.get("feature_s", 0)) for r in generations)
    total_verify_s = sum(float(v.get("verify_s", 0)) for v in verdicts.values())
    receipt = {
        "schema": "soma.wave1.spine-error-atlas.receipt/0.1",
        "run_id": args.run_id,
        "created_utc": _now(),
        "m1": "M-S1 Spine Error Atlas",
        "verdict": gate,
        "gate": {
            "rule": "For each frozen model, atlas-flagged heldout outputs must fail at >=3x the heldout base failure rate.",
            "flag_rule": "task risk = token_count-weighted mean logit-lens JSD over selected token types and all decoder layers; threshold = public 75th percentile; heldout never used to choose threshold.",
            "overall": gate,
            "models": {k: v.get("heldout_gate") for k, v in model_results.items() if k != "_combined"},
        },
        "split_manifest": manifest,
        "models": [
            {
                "model": model,
                "revision": next((r.get("model_revision") for r in recs if r.get("model") == model), None),
                "fingerprint_sha256": next((r.get("model_fingerprint_sha256") for r in recs if r.get("model") == model), None),
            }
            for model, recs in sorted(by_model.items())
        ],
        "seed": 0,
        "thinking_enabled": False,
        "max_new_tokens": next((r.get("max_new_tokens") for r in generations if r.get("max_new_tokens")), None),
        "hardware": {
            "generation": next((r.get("gpu") for r in generations if r.get("gpu")), None),
            "verification": "Apple M5 local cargo_test offline sandbox (macOS)",
        },
        "compute": {
            "generation_and_features_s": round(total_gen_s, 2),
            "verification_s": round(total_verify_s, 2),
            "output_bytes": total_output_bytes,
            "output_tokens": total_output_tokens,
            "model_bytes_per_model": {k: next((r.get("model_bytes") for r in recs), None) for k, recs in sorted(by_model.items())},
        },
        "records": {"path": "atlas_records.jsonl", "sha256": _sha_bytes(records_path.read_bytes())},
        "confusion_matrix": confusion,
        "limitations": [
            "Held-out split is locally generated from the deterministic frame/struct-layout generators; the hub's 2026-12 hidden rotation was not available to this run.",
            "One greedy sample per public task at the recorded cap; this is a pilot atlas, not a held-out general-capability claim.",
            "The atlas threshold is an unsupervised public-risk quantile; no heldout labels were used to choose it.",
            "Logit lens covers a deterministic sample of up to 8 generated tokens per token type per task and all decoder layers; it is not every token.",
            "Large model shard hashes use size plus first/last 1 MiB; full weight-byte identity is not claimed.",
        ],
    }
    receipt = _sign(receipt, args.private_key_file)
    _write_json(outdir / "receipt.json", receipt)
    print(json.dumps({"verdict": gate, "receipt": str(outdir / "receipt.json"), "confusion": confusion}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--public-dir", default=str(HERE / "tasks" / "public"))
    p.add_argument("--heldout-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_prepare)
    p = sub.add_parser("verify")
    p.add_argument("--public-dir", default=str(HERE / "tasks" / "public"))
    p.add_argument("--heldout-dir", required=True)
    p.add_argument("--generations", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--sandbox", default="auto")
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("atlas")
    p.add_argument("--generations", required=True)
    p.add_argument("--verdicts", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--flag-quantile", type=float, default=0.75)
    p.add_argument("--private-key-file")
    p.set_defaults(func=cmd_atlas)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

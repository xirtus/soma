#!/usr/bin/env python3
"""M-S2 Disagreement Organ: train/evaluate a tap-failure head on a spine.

The head consumes the mid-layer residual tap and the M-S1 logit-lens
Jensen-Shannon surprise.  Public tasks fit the head and choose a governed
threshold; the frozen held-out split is evaluated once for the KEEP gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from collections import Counter

import numpy as np

from soma.critic import TapFailureHead, tap_failure_decision


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def _sign(receipt: dict, key_file: str | None) -> dict:
    if not key_file:
        receipt["signature"] = None
        return receipt
    import soma_contract as sc
    key = pathlib.Path(key_file).read_text().strip()
    signed = sc.sign(receipt, key)
    sc.verify_signature(signed)
    return signed


def _feature_vector(rec: dict) -> np.ndarray:
    h_prompt = rec.get("h_mid_prompt")
    h_out = rec.get("h_mid_output_mean")
    if not h_prompt or not h_out:
        raise ValueError(f"generation {rec.get('id')} lacks h_mid tap")
    if len(h_prompt) != len(h_out):
        raise ValueError("h_mid prompt/output dimensions differ")
    return np.asarray(list(h_prompt) + list(h_out) + [float(rec.get("jsd_token_mean", 0.0))],
                      dtype=np.float64)


def _confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(np.sum((y == 1) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    fp = int(np.sum((y == 0) & pred))
    tn = int(np.sum((y == 0) & ~pred))
    positives = tp + fn
    negatives = fp + tn
    return {
        "n": int(len(y)),
        "positives": positives,
        "negatives": negatives,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "catch": (tp / positives) if positives else None,
        "false_fire": (fp / negatives) if negatives else None,
        "base_failure_rate": float(positives / len(y)) if len(y) else None,
    }


def _select_threshold(probs: np.ndarray, y: np.ndarray, fpr_limit: float) -> dict:
    # Include a deliberately above-all-scores threshold: "never escalate" is a
    # valid deterministic policy and must be representable even when a fitted
    # sigmoid saturates at exactly 1.0 for a public clean example.
    never = float(np.max(probs)) + 1e-9 if len(probs) else 1.0
    candidates = sorted(set([0.0, 1.0, never] + [float(x) for x in probs]))
    best = None
    for thr in candidates:
        pred = probs >= thr
        c = _confusion(y, pred)
        if c["false_fire"] is None or c["catch"] is None:
            continue
        if c["false_fire"] <= fpr_limit:
            key = (c["catch"], -c["false_fire"], thr)
            if best is None or key > best[0]:
                best = (key, thr, c)
    if best is None:
        return {"threshold": None, "selection": "unidentifiable",
                "reason": "no public threshold meets the false-fire limit",
                "confusion": None}
    _, thr, c = best
    return {"threshold": float(thr), "selection": "public_max_catch_with_false_fire_limit",
            "confusion": c}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", required=True)
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--private-key-file")
    ap.add_argument("--pca-dim", type=int, default=12)
    ap.add_argument("--false-fire-limit", type=float, default=0.10)
    ap.add_argument("--catch-target", type=float, default=0.50)
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(pathlib.Path(args.manifest).read_text())
    verdicts = {}
    for line in pathlib.Path(args.verdicts).read_text().splitlines():
        if line.strip():
            v = json.loads(line)
            verdicts[(v.get("model"), v["id"])] = v
    rows = []
    for line in pathlib.Path(args.generations).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        v = verdicts.get((rec["model"], rec["id"]))
        if v is None:
            continue
        rows.append((rec, v))
    if not rows:
        raise SystemExit("no generation/verdict pairs")
    models = sorted({rec["model"] for rec, _ in rows})
    if len(models) != 1:
        raise SystemExit(f"M-S2 expects one spine per head run, got {models}")
    model = models[0]
    by_split = {"public": [], "heldout": []}
    for rec, v in rows:
        if rec.get("split") not in by_split:
            continue
        by_split[rec["split"]].append((rec, v))
    if not by_split["public"] or not by_split["heldout"]:
        raise SystemExit("public and heldout rows are both required")

    def build(pairs):
        X = np.stack([_feature_vector(r) for r, _ in pairs], axis=0)
        y = np.asarray([0 if v["pass"] else 1 for _, v in pairs], dtype=int)
        return X, y

    X_train, y_train = build(by_split["public"])
    X_test, y_test = build(by_split["heldout"])
    head = TapFailureHead(pca_dim=args.pca_dim, seed=0)
    head.fit(X_train, y_train)
    p_train = head.predict_proba(X_train)
    p_test = head.predict_proba(X_test)
    threshold_info = _select_threshold(p_train, y_train, args.false_fire_limit)
    threshold = threshold_info["threshold"]
    if threshold is None:
        test_conf = None
        verdict = "KILL"
        reason = threshold_info["reason"]
    else:
        pred_test = p_test >= threshold
        test_conf = _confusion(y_test, pred_test)
        catch = test_conf["catch"]
        ff = test_conf["false_fire"]
        if catch is None or ff is None:
            verdict = "KILL"
            reason = "heldout missing one class (unidentifiable)"
        elif catch >= args.catch_target and ff <= args.false_fire_limit:
            verdict = "KEEP"
            reason = f"heldout catch {catch:.3f} >= {args.catch_target} and false-fire {ff:.3f} <= {args.false_fire_limit}"
        else:
            verdict = "KILL"
            reason = f"heldout catch {catch:.3f} or false-fire {ff:.3f} misses gate"
    policy_rows = []
    for (rec, v), prob in zip(by_split["heldout"], p_test):
        dec = tap_failure_decision(float(prob), threshold=threshold if threshold is not None else 1.0)
        policy_rows.append({
            "task_id": rec["id"], "split": "heldout", "model": rec["model"],
            "probability": float(prob), "actual_pass": bool(v["pass"]),
            "actual_failure": not bool(v["pass"]),
            "should_escalate": dec.should_escalate,
            "threshold": dec.threshold, "rule_id": dec.rule_id, "budget": dec.budget,
        })
    with (out / "predictions.jsonl").open("w") as f:
        for row in policy_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    receipt = {
        "schema": "soma.ms2.receipt/0.1",
        "run_id": args.run_id,
        "verdict": verdict,
        "reason": reason,
        "model": model,
        "model_revision": by_split["public"][0][0].get("model_revision"),
        "model_fingerprint_sha256": by_split["public"][0][0].get("model_fingerprint_sha256"),
        "split_manifest": manifest,
        "train_split": "public",
        "eval_split": "heldout",
        "feature": {
            "h_mid_prompt_dim": len(by_split["public"][0][0].get("h_mid_prompt") or []),
            "h_mid_output_dim": len(by_split["public"][0][0].get("h_mid_output_mean") or []),
            "jsd_token_mean": True,
            "pca_dim": head.pca_components_.shape[0],
        },
        "head": head.to_dict(),
        "threshold": threshold_info,
        "heldout_confusion": test_conf,
        "public_confusion": threshold_info["confusion"],
        "policy": {
            "rule_id": "M-S2-TAP-1",
            "budget": "one verifier/cartridge escalation per flagged output",
            "decision": "probability >= threshold; deterministic, no sampling",
        },
        "gate": {"catch_target": args.catch_target, "false_fire_limit": args.false_fire_limit},
        "artifacts": {
            "head_sha256": hashlib.sha256(
                json.dumps(head.to_dict(), sort_keys=True).encode()
            ).hexdigest(),
        },
    }
    receipt = _sign(receipt, args.private_key_file)
    _write(out / "receipt.json", receipt)
    _write(out / "head.json", head.to_dict())
    print(json.dumps({"verdict": verdict, "reason": reason, "threshold": threshold,
                      "test_confusion": test_conf, "receipt": str(out / "receipt.json")},
                     indent=2))


if __name__ == "__main__":
    main()

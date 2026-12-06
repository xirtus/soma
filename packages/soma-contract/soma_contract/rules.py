# SPDX-License-Identifier: Apache-2.0
"""Contract rules that JSON Schema cannot say (v0.2). Each rule has an id, used in CONTRACT.md, in the error
message and in the test vectors; soma_core::contract (Rust) implements the same ids the same way.

Rules run only on documents that already passed their schema."""
from __future__ import annotations

# Substrings that mark a metric as speed, time or memory (B2). Matched on the lowercased name.
SPEED_MARKERS = ("tok_s", "tok/s", "tokens_per_s", "per_second", "per_sec", "latency", "wall", "throughput",
                 "duration", "seconds", "memory", "rss", "ttft")


def speed_metric(name: str) -> bool:
    n = name.lower()
    return any(m in n for m in SPEED_MARKERS)


def sign_test_p(wins: int, losses: int) -> float:
    """P(X >= wins) for X ~ Binomial(wins + losses, 1/2), without logs or huge numbers:
    terms are binomial coefficients scaled so the middle one is 1, summed in index order."""
    n = wins + losses
    if n == 0:
        return 1.0
    m = n // 2
    t = [0.0] * (n + 1)
    t[m] = 1.0
    for k in range(m, n):
        t[k + 1] = t[k] * (n - k) / (k + 1)
    for k in range(m, 0, -1):
        t[k - 1] = t[k] * k / (n - k + 1)
    total = 0.0
    tail = 0.0
    for k in range(n + 1):
        total += t[k]
        if k >= wins:
            tail += t[k]
    return tail / total


def tolerance_ok(tol: float, p: float, n: int, k: float) -> bool:
    """tol == max(k * sqrt(p (1 - p) / n), 1 / n), compared squared (no square root, as in no_std Rust)."""
    want = max(k * k * p * (1.0 - p) / n, 1.0 / (n * n))
    return abs(tol * tol - want) <= 1e-9 * want


LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _craft(d):
    out = []
    for i, m in enumerate(d.get("adapter", {}).get("target_modules", [])):
        if m.rsplit(".", 1)[-1] not in LORA_TARGETS:
            out.append(("lora-targets", f"adapter/target_modules/{i}", f"{m!r} is not one of the seven projections"))
    files = {f["path"]: f for f in d["files"]}
    organ = d.get("organ")
    if organ is not None and d["kind"] != "organ":
        out.append(("organ-kind", "organ", "only kind = 'organ' crafts have an [organ] table"))
    if organ is not None:
        f = files.get(organ["weights"])
        if f is None or not organ["weights"].endswith(".gguf") or f.get("role", "weights") != "weights":
            out.append(("organ-weights", "organ/weights", f"{organ['weights']!r} must be a .gguf file listed in files with role weights"))
    seen = {d["base"]["hash"]}
    for i, c in enumerate(d.get("compatible", [])):
        if c["hash"] in seen:
            out.append(("compatible-distinct", f"compatible/{i}", "repeats base.hash or another compatible base"))
        seen.add(c["hash"])
    tv = d.get("router", {}).get("trigger_vec")
    if tv is not None and tv not in files:
        out.append(("trigger-in-files", "router/trigger_vec", f"{tv!r} is not listed in files"))
    p = d.get("provenance", {})
    if p.get("method") == "rebase":
        rf = p.get("rebased_from")
        if rf is None:
            out.append(("rebase-source", "provenance", "method rebase needs rebased_from"))
        elif rf["base"] == d["base"]["hash"]:
            out.append(("rebase-source", "provenance/rebased_from/base", "a rebase moves to a different base"))
    if p.get("method") == "merge" and len(p.get("parents", [])) < 2:
        out.append(("merge-parents", "provenance/parents", "a merge lists two or more parents"))
    return out


def _base(d):
    out = []
    if "parent" in d and d["parent"]["hash"] == d["hash"]:
        out.append(("base-parent", "parent/hash", "a base is not its own parent"))
    hs = [a["hash"] for a in d.get("absorbed", [])]
    if len(set(hs)) != len(hs):
        out.append(("absorbed-unique", "absorbed", "a craft is absorbed at most once"))
    return out


def _epoch(d):
    listed = {r["hash"] for r in d.get("receipts", [])}
    return [("epoch-receipt-listed", f"crafts/{i}/receipt", "the receipt is not listed under receipts")
            for i, c in enumerate(d.get("crafts", [])) if "receipt" in c and c["receipt"] not in listed]


def _metrics(m, path):
    return [("no-speed-metric", f"{path}/{k}", "speed, time and memory go under ext, not metrics") for k in sorted(m) if speed_metric(k)]


def _shard(suite, path):
    s = suite.get("shard")
    if s is not None and s["index"] >= s["count"]:
        return [("shard-range", f"{path}/shard", "index must be below count")]
    return []


def _report(d):
    return _metrics(d["metrics"], "metrics") + _shard(d["suite"], "suite")


def _receipt(d):
    from .core import evaluate_gate

    out = _shard(d["suite"], "suite")
    res, gate = d["results"], d["gate"]
    out += _metrics(res["baseline"], "results/baseline") + _metrics(res["candidate"], "results/candidate")
    pol = gate["policy"]
    ok, _ = evaluate_gate(res["baseline"], res["candidate"], res["primary_metric"], pol["min_delta"], pol["max_regression"])
    if gate["passed"] and not ok:
        out.append(("gate-consistent", "gate/passed", "the gate says passed but its own numbers do not satisfy its policy"))
    pt = gate.get("paired")
    if pt is not None:
        if abs(sign_test_p(pt["wins"], pt["losses"]) - pt["p_value"]) > 1e-9:
            out.append(("paired-pvalue", "gate/paired/p_value", "does not match the exact sign test on wins and losses"))
        elif gate["passed"] and pt["p_value"] > pt["alpha"]:
            out.append(("paired-gate", "gate/passed", "the gate says passed but the paired test is above alpha"))
        n = d["suite"].get("tasks")
        if n is not None and pt["wins"] + pt["losses"] + pt["ties"] > n:
            out.append(("paired-count", "gate/paired", "more paired tasks than the suite has"))
    hub = d["attestation"].get("hub")
    if hub is not None:
        if d["attestation"]["level"] != "hub":
            out.append(("hub-level", "attestation/hub", "only level = 'hub' receipts carry a hub attestation"))
        if hub["role"] == "hidden" and d["suite"]["visibility"] != "hidden":
            out.append(("hub-hidden", "attestation/hub/role", "a hidden-role receipt is for a hidden suite"))
        k = hub.get("k", 2)
        for i, r in enumerate(hub["reproduced"]):
            if not tolerance_ok(r["tolerance"], r["measured"], r["n"], k):
                out.append(("reproduce-tolerance", f"attestation/hub/reproduced/{i}/tolerance", "is not max(k*sqrt(p(1-p)/n), 1/n)"))
            elif r["agrees"] != (abs(r["claimed"] - r["measured"]) <= r["tolerance"] + 1e-12):
                out.append(("reproduce-tolerance", f"attestation/hub/reproduced/{i}/agrees", "contradicts claimed, measured and tolerance"))
            if not r["agrees"] and gate["passed"]:
                out.append(("reproduce-gate", "gate/passed", "an author claim did not reproduce, so the gate cannot pass"))
    return out


RULES = {"manifest": lambda d: [], "epoch": _epoch, "craft": _craft, "base": _base, "eval_report": _report, "receipt": _receipt}


def rule_errors(doc: dict, kind: str) -> list[tuple[str, str, str]]:
    """(rule id, path, message) for every v0.2 rule the document breaks."""
    return RULES[kind](doc)

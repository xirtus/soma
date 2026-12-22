#!/usr/bin/env python3
"""soma_efe_meta_scheduler.py — Wall #5 Moonshot #51 + #53 (`EFE` + Thompson Sampling):

Reads `docs/trajectories/episodes.jsonl`, computes Beta-Bernoulli KEEP posteriors and
Expected Free Energy (`EFE = -Epistemic_Value - Pragmatic_Value`) across all RSI wave
families, and outputs ranked next-wave recommendations.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path


def main() -> None:
    db = Path("/Users/xmacbookm5/Projects/soma/docs/trajectories/episodes.jsonl")
    stats = defaultdict(lambda: {"keep": 0, "kill": 0})
    total = 0
    for line in db.read_text().splitlines():
        if not line.strip():
            continue
        ep = json.loads(line)
        total += 1
        passed = bool(ep.get("verifier", {}).get("passed", False))
        tags = ep.get("tags", [])
        fam = "other"
        for cand in ("cascade", "dora", "qera", "mp-bulk", "ternary", "stiefel-osrm", "repo-edit", "ood-router", "batching", "tempering"):
            if cand in tags:
                fam = cand
                break
        if passed:
            stats[fam]["keep"] += 1
        else:
            stats[fam]["kill"] += 1

    ranked = []
    for fam, s in stats.items():
        a, b = s["keep"] + 1.0, s["kill"] + 1.0
        n = a + b
        pragmatic = a / n  # posterior keep probability
        epistemic = math.sqrt((a * b) / (n * n * (n + 1.0)))  # posterior std (information gain)
        efe = -(0.65 * pragmatic + 0.35 * epistemic)
        ranked.append((efe, fam, s["keep"], s["kill"], round(pragmatic, 3), round(epistemic, 3)))

    ranked.sort()
    print(f"=== SOMA EFE META-SCHEDULER ({total} episodes) ===")
    for efe, fam, k, l, p, ep in ranked:
        print(f"  [{fam:14s}] KEEP={k:2d} KILL={l:2d} | Pragmatic={p:.3f} | Epistemic={ep:.3f} | EFE={efe:+.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Aggregate results/seed*.json into markdown tables (mean [min-max] over seeds)."""
import glob
import json

import numpy as np

runs = {}
for f in sorted(glob.glob("results/seed*.json")):
    for seed, r in json.load(open(f))["seeds"].items():
        runs[seed] = r
names = list(next(iter(runs.values())))


def cell(vals):
    v = 100 * np.array(vals)
    return f"{v.mean():.1f} [{v.min():.1f}-{v.max():.1f}]"


def get(name, phase, key, metric="struct_exact"):
    return cell([runs[s][name][phase][key][metric] for s in runs])


print(f"Seeds: {len(runs)}. Cells are mean [min-max] in %.\n")
print("### Experiment 1: size generalisation on #[repr(C)] (whole-struct exact match)\n")
print("| model | params | 16-32B (train dist) | 33-63B | 64-128B | per-field pad acc @64-128B |")
print("|---|---|---|---|---|---|")
for n in names:
    print(f"| {n} | {runs[next(iter(runs))][n]['params']:,} | "
          + " | ".join(get(n, "after_a", f"C | {b}") for b in ("16-32B (train dist)", "33-63B", "64-128B"))
          + f" | {get(n, 'after_a', 'C | 64-128B', 'field_pad_acc')} |")
print("\n### Experiment 2: learn packed + packed(2) with no repr(C) replay (whole-struct exact match)\n")
print("| model | repr(C) 16-32B before | repr(C) 16-32B after | repr(C) 64-128B before | repr(C) 64-128B after "
      "| packed 64-128B | packed(2) 16-32B | packed(2) 64-128B |")
print("|---|---|---|---|---|---|---|---|")
for n in names:
    print(f"| {n} | " + " | ".join([
        get(n, "after_a", "C | 16-32B (train dist)"), get(n, "after_b", "C | 16-32B (train dist)"),
        get(n, "after_a", "C | 64-128B"), get(n, "after_b", "C | 64-128B"),
        get(n, "after_b", "packed | 64-128B"), get(n, "after_b", "packed(2) | 16-32B (train dist)"),
        get(n, "after_b", "packed(2) | 64-128B")]) + " |")
print("\n### packed(2) exact match on 16-32B after k new-rule training steps (batch 64)\n")
ks = [k for k, _ in runs[next(iter(runs))][names[0]]["packed2_curve"]]
print("| model | " + " | ".join(f"k={k}" for k in ks) + " |")
print("|---|" + "---|" * len(ks))
for n in names:
    print(f"| {n} | " + " | ".join(cell([runs[s][n]["packed2_curve"][i][1] for s in runs]) for i in range(len(ks))) + " |")
print("\n### Wall clock (single CPU thread, seconds for the whole run)\n")
print("| model | seconds |\n|---|---|")
for n in names:
    print(f"| {n} | {np.mean([runs[s][n]['sec_total'] for s in runs]):.0f} |")

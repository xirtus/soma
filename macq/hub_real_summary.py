#!/usr/bin/env python3
"""Writes the summary of a macq/hub_real_run.sh run (markdown on stdout) from the files it kept."""
import argparse
import json
import platform
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
for k in ("verify", "pull", "node", "nest", "hub-sandbox", "zebra", "base-id", "craft-hash"):
    ap.add_argument("--" + k, default="")
a = ap.parse_args()
out = Path(a.out)


def read(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def family(task_id):
    return task_id.rsplit("-", 1)[0]


def by_family(rep):
    fams = {}
    for t in (rep or {}).get("tasks", []):
        f = fams.setdefault(family(t["id"]), [0, 0])
        f[0] += int(t.get("score", 0) >= 1.0)
        f[1] += 1
    return fams


def cell(fams, f):
    return "%d/%d" % tuple(fams[f]) if f in fams else "-"


def total(fams):
    return "%d/%d" % (sum(v[0] for v in fams.values()), sum(v[1] for v in fams.values())) if fams else "-"


R = out / "hub-private-reports"
base, cand, receipt = read(R / "soma-coding-hidden-baseline.json"), read(R / "soma-coding-hidden-candidate.json"), read(R / "hub-soma-coding-hidden.json")
state = read(out / "hub-private-state.json") or {}
hub = read(out / "hub-public/hub.json") or {}
verified = a.verify == "0"
w = sys.stdout.write

w("\n## The hub run\n\n")
w(f"Machine: {platform.platform()}. Server: {a.zebra}. Base: `{a.base_id}`.\n\n")
w(f"Craft `{state.get('name', '?')}@{state.get('version', '?')}`, `{state.get('schema', '?')}`, hash `{a.craft_hash}`, signed by author key `{state.get('author_key', '?')}`.\n\n")
if receipt is None:
    w(f"**No hub receipt was written** (`submit --verify` exit code {a.verify}). See `submit-verify.txt`.\n")
    sys.exit(0)
bf, cf = by_family(base), by_family(cand)
fams = sorted(set(bf) | set(cf))
w("Held-out tasks, one run each at temperature 0 (tasks passed):\n\n")
w("| | all | " + " | ".join(fams) + " |\n|---|---|" + "---|" * len(fams) + "\n")
w("| base alone | " + total(bf) + " | " + " | ".join(cell(bf, f) for f in fams) + " |\n")
w("| base + craft | " + total(cf) + " | " + " | ".join(cell(cf, f) for f in fams) + " |\n\n")
g, att, res = receipt["gate"], receipt["attestation"], receipt["results"]
pm = res["primary_metric"]
w(f"Hub gate: **{'passed' if g['passed'] else 'failed'}** ({pm} {res['baseline'][pm]:.3f} to {res['candidate'][pm]:.3f}, "
  f"needs +{g['policy']['min_delta']}, no other metric may drop more than {g['policy']['max_regression']}).")
if g.get("reasons"):
    w(" Reasons: " + "; ".join(g["reasons"]) + ".")
w("\n\n")
w(f"- Outcome: **{'VERIFIED, published to canary' if verified else 'REJECTED, not published'}**.\n")
w(f"- Receipt: `{receipt['schema']}`, `attestation.level = {att['level']}`, signed by hub key `{receipt['signature']['public_key']}`"
  f"{' (the key in hub.json)' if receipt['signature']['public_key'] == hub.get('public_key') else ''}.\n")
w(f"- Base check: `{receipt.get('ext', {}).get('hub', {}).get('base_check', '?')}` (the hub hashed the MLX folder Zebra's import was made from).\n")
w(f"- Sandbox in the receipt: kind `{att['sandbox']['kind']}`, network {'reachable' if att['sandbox']['network'] else 'cut'}. "
  f"Nested sandbox on this OS: {a.nest}. The eval runner's own sandbox around model-written code: "
  f"`{(receipt.get('ext', {}).get('hub', {}).get('verifier_sandbox') or {}).get('kind', '?')}`.\n")
claims = att.get("hub", {}).get("reproduced", [])
nc = receipt.get("ext", {}).get("hub", {}).get("not_compared", [])
w(f"- Author claims on this suite: {len(claims)} compared, {len(nc)} not compared"
  + (" (the author's own receipt is from the nightly gate's tasks, a different suite from the hub's)" if nc and not claims else "") + ".\n")
w(f"- Suite: `{receipt['suite']['id']}` rotation `{receipt['suite'].get('rotation', '')}`, {receipt['suite'].get('tasks', '?')} tasks, hash `{receipt['suite']['hash']}`.\n\n")

w("## The second node\n\n")
if a.pull == "0":
    w("A fresh bundle on the same base pulled the craft by name with the hub key pinned: signatures, hashes, receipt and base all checked, and it landed in `staging/pulled/`.\n\n")
elif a.pull == "skipped":
    w("Not run: the hub did not publish the craft.\n")
else:
    w(f"**Pull failed** (exit {a.pull}); see `pull.txt`.\n")
nb = read(out / "node-baseline.json")
node_receipts = [r for r in (read(p) for p in sorted((out / "node-receipts").glob("*.json"))) if r and r.get("schema", "").startswith("soma.receipt/") and r.get("attestation", {}).get("level") != "hub"]
if a.node == "0" and node_receipts:
    r = node_receipts[-1]
    m = r["results"]["primary_metric"]
    w(f"The node's own gate, on {r['suite'].get('tasks', '?')} fresh tasks of its own, Zebra serving the pulled craft: "
      f"{m} {r['results']['baseline'][m]:.3f} to {r['results']['candidate'][m]:.3f}, gate {'passed' if r['gate']['passed'] else 'failed'}. See `node-promote.txt` and `node-status.txt`.\n")
elif a.node == "skipped":
    w("The node's own gate was not run.\n")
else:
    w(f"The node's own gate did not promote the craft (`soma promote` exit: {a.node}); see `node-promote.txt`."
      + (f" Node baseline: {nb['metrics'].get('pass_rate', 0):.3f}." if nb else "") + "\n")

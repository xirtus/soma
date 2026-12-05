# SPDX-License-Identifier: GPL-3.0-or-later
"""soma: manage a .soma bundle.

  soma init <dir> --name NAME --base-id ID (--base-path DIR | --base-hash HASH) [--quantization Q]
  soma status [-C dir]            active epoch, crafts, last flips
  soma verify [-C dir]            full integrity check of the active epoch
  soma promote <craft-dir> --verifier "CMD {endpoint} {out}" (--baseline URL | --baseline-report FILE) --candidate URL [-C dir]
  soma rollback [--to N] [-C dir]
  soma ask "prompt" [-C dir]
  soma log [-n 20] [-C dir]
"""
from __future__ import annotations

import argparse
import json
import sys

import soma_contract as sc

from .bundle import Bundle, BundleError
from .models import ModelError
from .orchestrator import Soma
from .verify import CommandVerifier, VerifierError


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="soma", description="Manage a .soma bundle")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("-C", "--bundle", default=".", help="bundle directory (default: current directory)")
        return p

    p = sub.add_parser("init")
    p.add_argument("dir")
    p.add_argument("--name", required=True)
    p.add_argument("--base-id", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--base-path", help="directory of base weights; its tree hash is computed")
    g.add_argument("--base-hash")
    p.add_argument("--quantization")
    common(sub.add_parser("status"))
    common(sub.add_parser("verify"))
    p = common(sub.add_parser("promote"))
    p.add_argument("craft")
    p.add_argument("--verifier", required=True, help="command template with {endpoint} {model} {out} {seed}")
    p.add_argument("--baseline", default="", help="URL serving the bare base")
    p.add_argument("--baseline-report", help="reuse a saved baseline eval report instead of running the base again")
    p.add_argument("--candidate", required=True, help="URL serving base + this craft")
    p.add_argument("--model", default="default")
    p.add_argument("--metric", default="pass_rate")
    p.add_argument("--min-delta", type=float, default=0.01)
    p.add_argument("--max-regression", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p = common(sub.add_parser("rollback"))
    p.add_argument("--to", type=int)
    p.add_argument("--reason", default="")
    p = common(sub.add_parser("ask"))
    p.add_argument("prompt")
    p.add_argument("--role", default="chat")
    p = common(sub.add_parser("log"))
    p.add_argument("-n", type=int, default=20)

    a = ap.parse_args(argv)
    try:
        if a.cmd == "init":
            base = {"model_id": a.base_id, "hash": a.base_hash or sc.tree_hash(a.base_path)}
            if a.quantization:
                base["quantization"] = a.quantization
            b = Bundle.init(a.dir, name=a.name, base=base)
            print(f"created {b.root} at epoch 0, base {base['hash']}")
            return 0
        b = Bundle(a.bundle)
        if a.cmd == "status":
            m, e = b.manifest(), b.active()
            print(f"bundle   {m['bundle']}")
            print(f"epoch    {e['epoch']}  ({e.get('reason', '')})")
            print(f"base     {e['spine']['model_id']}  {e['spine']['hash'][:19]}…")
            for c in e.get("crafts", []):
                print(f"craft    {c['name']} {c['version']}  {c.get('mount', 'on_demand')}  {c['hash'][:19]}…")
            for h in e.get("handbooks", []):
                print(f"handbook {h['name']} {h['version']}")
            for k, v in sorted(e.get("scores", {}).items()):
                print(f"score    {k} = {v}")
            for j in b.journal()[-5:]:
                print(f"flip     {j['ts']}  {j['action']} -> {j['to']}  {j.get('reason', '')}")
        elif a.cmd == "verify":
            e = b.verify()
            print(f"ok: epoch {e['epoch']} with {len(e.get('crafts', []))} crafts and {len(e.get('handbooks', []))} handbooks")
        elif a.cmd == "promote":
            if not a.baseline and not a.baseline_report:
                print("error: give --baseline URL or --baseline-report FILE", file=sys.stderr)
                return 2
            cached = sc.load(a.baseline_report, "eval_report") if a.baseline_report else None
            res = Soma(b).try_promote(
                a.craft, CommandVerifier(a.verifier), baseline_endpoint=a.baseline, candidate_endpoint=a.candidate,
                baseline_report=cached,
                model=a.model, primary_metric=a.metric, min_delta=a.min_delta, max_regression=a.max_regression, seed=a.seed,
            )
            r = res.receipt["results"]
            print(f"{a.metric}: {r['baseline'].get(a.metric)} -> {r['candidate'].get(a.metric)}")
            if res.promoted:
                print(f"promoted: now at epoch {res.epoch['epoch']}")
            else:
                print("rejected: " + "; ".join(res.reasons))
                return 3
        elif a.cmd == "rollback":
            e = Soma(b).rollback(a.to, a.reason)
            print(f"rolled back: now at epoch {e['epoch']}")
        elif a.cmd == "ask":
            r = Soma(b).respond(a.prompt, role=a.role)
            print(r.text)
        elif a.cmd == "log":
            recs = list(Soma(b).log.read())[-a.n:]
            for r in recs:
                print(json.dumps(r, ensure_ascii=False))
    except (BundleError, sc.ContractError, ModelError, VerifierError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""`fnords` command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import runner
from .recipe import load_recipe


def _plan(args) -> int:
    recipe = load_recipe(args.recipe)
    print(f"{recipe.name}: base={recipe.base}")
    for p in runner.plan(recipe):
        reads = [f"model={p.model}"]
        reads += [f"{k}={v}" for k in ("teacher", "adapter", "baseline") if (v := getattr(p, k))]
        print(f"  {p.id:<24} {p.stage.stage:<16} {' '.join(reads)}")
    return 0


def _run(args) -> int:
    recipe = load_recipe(args.recipe)
    try:
        runner.run(recipe, workdir=args.workdir, force=args.force, until=args.until)
    except runner.GateFailed as e:
        print(f"[gate failed] {e}", file=sys.stderr)
        return 2
    except Exception as e:  # state.json already records which stage failed
        print(f"[failed] {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


def _status(args) -> int:
    recipe = load_recipe(args.recipe)
    workdir = Path(args.workdir or recipe.workdir or f"runs/{recipe.name}")
    state = runner._load_state(workdir)
    for p in runner.plan(recipe):
        e = state["stages"].get(p.id)
        status = "pending" if e is None else e["status"]
        if e and e["digest"] != p.digest:
            status = "stale"
        print(f"  {p.id:<24} {status}")
        if args.verbose and e and "result" in e:
            print("    " + json.dumps(e["result"]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fnords", description="Declarative MLX model refinery.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, help_ in (
        ("plan", _plan, "validate a recipe and show what each stage reads (no MLX needed)"),
        ("run", _run, "run a recipe, resuming finished stages"),
        ("status", _status, "show per-stage status for a workdir"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("recipe")
        p.set_defaults(fn=fn)
        if name != "plan":
            p.add_argument("--workdir")
        if name == "run":
            p.add_argument("--force", action="store_true", help="re-run every stage")
            p.add_argument("--until", help="stop after this stage id")
        if name == "status":
            p.add_argument("-v", "--verbose", action="store_true")
    from .distillery.cli import add_parser

    add_parser(sub)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

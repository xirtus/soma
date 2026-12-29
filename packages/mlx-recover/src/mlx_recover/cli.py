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
        if args.traceback:
            raise
        print(f"[failed] {type(e).__name__}: {e}  (re-run with --traceback for details)", file=sys.stderr)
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


def _calib(args) -> int:
    from .calib import build, build_from_config
    from .recipe import CalibConfig

    if args.kind == "code":
        mix = dict(zip(("synth", "task", "repo"), args.mix))
        cfg = CalibConfig(kind="code", repos=args.sources, skip=args.skip, exclude_suite=args.exclude_suite,
                          synth_per_family=args.synth_per_family, mix=mix, docs=args.docs,
                          max_rows=args.max_rows, chunk_chars=args.chunk_chars, seed=args.seed,
                          include_eval_sources=args.include_eval_sources)
        print(json.dumps(build_from_config(cfg, args.out), indent=1))
        return 0
    if not args.sources:
        raise SystemExit("calib: give the directories to read")
    print(json.dumps(build(args.sources, args.out, args.max_rows, args.chunk_chars, args.seed,
                           chat=args.chat, chat_share=args.chat_share, skip=args.skip,
                           include_eval_sources=args.include_eval_sources), indent=1))
    return 0


def _compare(args) -> int:
    """One row per gate: what each branch of a recipe costs and what it keeps."""
    recipe = load_recipe(args.recipe)
    workdir = Path(args.workdir or recipe.workdir or f"runs/{recipe.name}")
    state = runner._load_state(workdir)["stages"]
    cols = ("gate", "model", "adapter", "bpw", "MB", "ppl_ratio", "kl", "top1", "peak_GB")
    rows = []
    for p in runner.plan(recipe):
        e = state.get(p.id)
        if p.stage.stage != "validate_gate" or not e or "result" not in e:
            continue
        m = e["result"]["metrics"]
        peak = max((state[q.id].get("peak_memory_gb", 0) for q in runner.plan(recipe) if q.id in state and (q.id == p.model or q.model == p.model)), default=0)
        fmt = lambda v, f: "-" if v is None else format(v, f)  # noqa: E731
        rows.append((
            p.id, p.model, "yes" if e["result"].get("adapter") else "-",
            fmt(m.get("bits_per_weight"), ".2f"), fmt(m.get("weights_mb"), ".0f"),
            fmt(m.get("ppl_ratio", 1.0 if p.baseline is None and p.model == "base" else None), ".3f"),
            fmt(m.get("kl"), ".4f"), fmt(m.get("top1_agreement"), ".3f"), fmt(peak or None, ".1f"),
        ))
    if not rows:
        print("no finished gates in", workdir)
        return 1
    widths = [max(len(str(r[i])) for r in rows + [cols]) for i in range(len(cols))]
    for r in [cols] + rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(r, widths)))
    return 0


def _ui(args) -> int:
    from .refinery_ui import serve

    return serve(
        host=args.host,
        port=args.port,
        recipes_dir=args.recipes_dir,
        runs_dir=args.runs_dir,
        crafts_dir=args.crafts_dir,
        auth_token=args.auth_token,
        allow_live_blender=args.allow_live_blender,
    )


def _export(args) -> int:
    from .export import export

    recipe = load_recipe(args.recipe)
    workdir = Path(args.workdir or recipe.workdir or f"runs/{recipe.name}")
    print(json.dumps(export(
        recipe, workdir, Path(args.out), args.repo_id, args.craft_repo_id,
        recipe_path=args.recipe,
    ), indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fnords", description="Declarative MLX model refinery.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, help_ in (
        ("plan", _plan, "validate a recipe and show what each stage reads (no MLX needed)"),
        ("run", _run, "run a recipe, resuming finished stages"),
        ("status", _status, "show per-stage status for a workdir"),
        ("compare", _compare, "table of every gate: size against quality, one row per branch"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("recipe")
        p.set_defaults(fn=fn)
        if name != "plan":
            p.add_argument("--workdir")
        if name == "run":
            p.add_argument("--force", action="store_true", help="re-run every stage")
            p.add_argument("--until", help="stop after this stage id")
            p.add_argument("--traceback", action="store_true", help="show the full traceback when a stage fails")
        if name == "status":
            p.add_argument("-v", "--verbose", action="store_true")
    from .distillery.cli import add_parser

    add_parser(sub)
    c = sub.add_parser("calib", help="build calibration text from local repositories or eval-shaped code")
    c.add_argument("sources", nargs="*", help="directories to read (kind code: only for a repo share)")
    c.add_argument("--kind", choices=["repos", "code"], default="repos")
    c.add_argument("--skip", action="append", default=[], help="glob on paths relative to a source root (repeatable)")
    c.add_argument("--include-eval-sources", action="store_true",
                   help="do not auto-exclude evals/tasks/* and data/candidates/* from repo text")
    c.add_argument("--exclude-suite", choices=["smoke", "full"], default="smoke", help="kind code: eval tier the gate scores")
    c.add_argument("--synth-per-family", type=int, default=100)
    c.add_argument("--mix", type=float, nargs=3, default=[0.5, 0.5, 0.0], metavar=("SYNTH", "TASK", "REPO"))
    c.add_argument("--docs", help="kind code: a data/calib_docs.py output to use instead of running it")
    c.add_argument("--out", required=True)
    c.add_argument("--max-rows", type=int, default=2000)
    c.add_argument("--chunk-chars", type=int, default=1500)
    c.add_argument("--chat", help=".jsonl of {messages: [...]} rows to mix in")
    c.add_argument("--chat-share", type=float, default=0.25)
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(fn=_calib)
    u = sub.add_parser("ui", help="launch Fnord's Model Refinery local web studio")
    u.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    u.add_argument("--port", type=int, default=7890, help="bind port (default: 7890)")
    u.add_argument("--recipes-dir", help="directory containing recipe *.yaml files")
    u.add_argument("--runs-dir", help="directory containing run workdirs with state.json")
    u.add_argument("--crafts-dir", help="root directory for craft verification paths (default: cwd)")
    u.add_argument("--auth-token", help="explicit bearer token for mutating API calls (default: random per session)")
    u.add_argument("--allow-live-blender", action="store_true",
                   help="allow force_dry_run=false to execute headless Blender from the local UI")
    u.set_defaults(fn=_ui)

    x = sub.add_parser("export", help="write publishable folders: the quantized base with a model card, and its craft re-pinned to it")
    x.add_argument("recipe")
    x.add_argument("--workdir")
    x.add_argument("--out", required=True, help="where the two folders go")
    x.add_argument("--repo-id", required=True, help="the id the base will be published under, e.g. you/Qwen3-0.6B-4bit-fnords")
    x.add_argument("--craft-repo-id", help="default: <repo-id>-craft")
    x.set_defaults(fn=_export)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

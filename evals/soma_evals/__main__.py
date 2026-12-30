# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import sys
from pathlib import Path

from . import RUNNER_VERSION, SMOKE_CHARS, SUITE_ID, families, prompt, report, runner, validate, verify
from .build import write_task
from .task import TaskError, load_suite, suite_digest

HERE = Path(__file__).resolve().parent.parent


def _resolve_split(a):
    split = getattr(a, "split", None)
    rotation = getattr(a, "rotation", None)
    suite_dir = getattr(a, "suite_dir", None)
    if split is None:
        if rotation:
            split = "hidden"
        elif suite_dir:
            sys.exit("custom --suite-dir requires --split public or --split hidden")
        else:
            split = "public"
    if rotation and split != "hidden":
        sys.exit("--rotation requires --split hidden")
    return split


def _suite_root(a):
    split = _resolve_split(a)
    if a.suite_dir:
        return Path(a.suite_dir)
    if split == "hidden":
        d = os.environ.get("SOMA_EVALS_HIDDEN_DIR")
        if not d:
            sys.exit("hidden split: pass --suite-dir or set SOMA_EVALS_HIDDEN_DIR (the hub holds these tasks)")
        return Path(d)
    return HERE / "tasks" / split


def _prompt_chars(t):
    return sum(len(m["content"]) for m in prompt.build_messages(t))


def _select(a):
    tasks = load_suite(_suite_root(a), a.task)
    if getattr(a, "smoke", False):
        tasks = [t for t in tasks if _prompt_chars(t) <= SMOKE_CHARS]
    return tasks


def cmd_list(a):
    tasks = _select(a)
    for t in tasks:
        print(f"{t.id:28} {t.kind:10} {_prompt_chars(t):>6} chars  {t.title}")
    print(f"\n{len(tasks)} tasks, suite hash {suite_digest(tasks)}")


def cmd_validate(a):
    tasks = _select(a)
    bad = 0
    for t, (ok, msg, _) in validate.check_suite(tasks, a.jobs):
        print(f"{'ok  ' if ok else 'FAIL'} {t.id}: {msg}")
        bad += not ok
    print(f"\n{len(tasks) - bad}/{len(tasks)} tasks valid, suite hash {suite_digest(tasks)}")
    sys.exit(1 if bad else 0)


def cmd_run(a):
    tasks = _select(a)
    if not tasks:
        sys.exit("no tasks selected")
    split = _resolve_split(a)
    try:
        sandbox_cfg = verify.sandbox(a.sandbox)
    except ValueError as e:
        sys.exit(str(e))
    opts = {"endpoint": a.endpoint, "model": a.model, "temperature": a.temperature, "seed": a.seed,
            "max_tokens": a.max_tokens, "samples": a.samples, "jobs": a.jobs,
            "request_timeout": a.request_timeout, "api_key": os.environ.get(a.api_key_env or "", None),
            "sandbox": sandbox_cfg}
    meta = {"id": SUITE_ID + ("-partial" if a.task else "-smoke" if a.smoke else ""), "version": RUNNER_VERSION,
            "visibility": split}
    if a.rotation:
        meta["rotation"] = a.rotation
    hide = split == "hidden" and not a.hidden_detail
    doc, results = runner.run_suite(tasks, opts, meta, transcript_dir=a.transcripts, hide_tasks=hide)
    n_ep = sum(1 for r in results if r["failure"] == "endpoint_error")
    n_infra = sum(1 for r in results if r["failure"] == "infra_error")
    if n_ep or n_infra:
        # Contract: non-zero exit means infrastructure error, no report, no decision.
        details = []
        if n_ep:
            details.append(f"{n_ep} of {len(results)} tasks got no answer from the endpoint")
        if n_infra:
            details.append(f"{n_infra} of {len(results)} tasks hit an infrastructure error")
        sys.exit("; ".join(details) + ". No report written: a dead server or broken harness is not a 0% model.")
    checked = report.validate(doc)
    Path(a.out).write_text(json.dumps(doc, indent=2) + "\n")
    e = doc["ext"]["soma_evals"]
    print(f"{e['passed']}/{e['total']} passed ({doc['metrics']['pass_rate']:.1%}). Report: {a.out}"
          + ("" if checked else " (not schema-checked: soma_contract is not installed)"))
    if a.min_pass_rate is not None and doc["metrics"]["pass_rate"] < a.min_pass_rate:
        sys.exit(2)


def cmd_holdout(a):
    """Commits and seeds the suite is built from. Training-data harvesters must skip them."""
    for t in load_suite(_suite_root(a), a.task):
        s = t.source
        if s.get("origin") == "harvest":
            print(f"commit\t{s.get('repo')}\t{s.get('commit')}\t{s.get('crate')}")
        elif s.get("origin") == "generator":
            print(f"seed\t{s.get('family')}\t{s.get('seed')}\t")


def cmd_gen(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.secret_env:
        secret = os.environ.get(a.secret_env, "").encode()
        if not secret or not a.epoch:
            sys.exit("--secret-env needs the variable set and --rotation given")
        seeds = [families.derive_seed(secret, a.epoch, a.family, i) for i in range(a.count)]
    else:
        seeds = a.seed or list(range(a.count))
    for s in seeds:
        d = write_task(out, families.FAMILIES[a.family](s), overwrite=a.overwrite)
        print(d)


def cmd_promote(a):
    from . import promote
    promote.main(a)


def main(argv=None):
    p = argparse.ArgumentParser(prog="soma-eval", description="Deterministic coding eval suite for Soma.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--split", default=None, choices=["public", "hidden"],
                        help="task split (default: public; hidden requires --suite-dir or SOMA_EVALS_HIDDEN_DIR)")
        sp.add_argument("--suite-dir", help="directory of task directories (overrides --split's location)")
        sp.add_argument("--task", action="append", help="only tasks whose id contains this (repeatable)")
        sp.add_argument("--smoke", action="store_true",
                        help=f"only tasks whose whole prompt is at most {SMOKE_CHARS} characters: quick, fits small models")
        sp.add_argument("--jobs", type=int, default=4)

    sp = sub.add_parser("list", help="list tasks and print the suite digest"); common(sp); sp.set_defaults(f=cmd_list)
    sp = sub.add_parser("validate", help="check each task fails as shipped and passes with its solution")
    common(sp); sp.set_defaults(f=cmd_validate)

    sp = sub.add_parser("holdout", help="print the commits and seeds behind the tasks, for training data to exclude")
    common(sp); sp.set_defaults(f=cmd_holdout)

    sp = sub.add_parser("run", help="run a model behind an OpenAI-compatible endpoint and write an eval report")
    common(sp)
    sp.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    sp.add_argument("--model", required=True)
    sp.add_argument("--out", default="eval_report.json")
    sp.add_argument("--temperature", type=float, default=0.0)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--max-tokens", type=int, default=8192)
    sp.add_argument("--samples", type=int, default=1, help="answers per task; a task passes only if all pass")
    sp.add_argument("--request-timeout", type=float, default=1800)
    sp.add_argument("--api-key-env", help="name of the env var holding an API key, if the endpoint needs one")
    sp.add_argument("--sandbox", default="auto", choices=["auto", "macos", "linux", "none"],
                    help="how model-written code is confined when cargo runs it (auto: no-network sandbox if available)")
    sp.add_argument("--rotation", help="hidden-split rotation label, recorded as suite.rotation")
    sp.add_argument("--hidden-detail", action="store_true", help="keep per-task rows in a hidden-split report (hub-internal)")
    sp.add_argument("--transcripts", help="directory for raw replies and verifier logs (never part of the report)")
    sp.add_argument("--min-pass-rate", type=float, help="exit 2 if the pass rate is below this (standalone gating)")
    sp.set_defaults(f=cmd_run)

    sp = sub.add_parser("gen", help="generate tasks from a seeded family")
    sp.add_argument("family", choices=sorted(families.FAMILIES))
    sp.add_argument("--out", required=True)
    sp.add_argument("--seed", type=int, action="append")
    sp.add_argument("--count", type=int, default=4)
    sp.add_argument("--secret-env", help="env var holding the hub secret: derive hidden seeds from it and --rotation")
    sp.add_argument("--rotation", dest="epoch", help="rotation label, e.g. 2027-01")
    sp.add_argument("--overwrite", action="store_true")
    sp.set_defaults(f=cmd_gen)

    sp = sub.add_parser("promote", help="turn a harvested fix commit into a task and validate it")
    sp.add_argument("--repo", required=True, help="path to a local git clone")
    sp.add_argument("--candidates", help="JSONL from data/harvest_git.py; promotes each one that validates")
    sp.add_argument("--commit", help="a single fix commit (with --crate)")
    sp.add_argument("--crate", help="crate directory inside the repo, e.g. crates/sex-xml")
    sp.add_argument("--out", required=True, help="suite directory to write tasks into")
    sp.add_argument("--limit", type=int, default=0)
    sp.add_argument("--repo-name", help="name recorded as the source, e.g. xirtus/Sex")
    sp.add_argument("--license", default="", help="SPDX id of the source repo")
    sp.add_argument("--overwrite", action="store_true")
    sp.set_defaults(f=cmd_promote)

    a = p.parse_args(argv)
    try:
        a.f(a)
    except TaskError as e:
        sys.exit(f"task error: {e}")


if __name__ == "__main__":
    main()

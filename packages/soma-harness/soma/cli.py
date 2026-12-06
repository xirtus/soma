# SPDX-License-Identifier: GPL-3.0-or-later
"""soma: manage a .soma bundle.

  soma init <dir> --name NAME --base-id ID (--base-path DIR | --base-hash HASH) [--quantization Q]
  soma status [-C dir]            active epoch, crafts, last flips
  soma verify [-C dir]            full integrity check of the active epoch
  soma promote <craft-dir> --verifier "CMD {endpoint} {out}" (--baseline URL | --baseline-report FILE) --candidate URL [-C dir]
  soma rollback [--to N] [-C dir]
  soma ask "prompt" [-C dir]
  soma log [-n 20] [-C dir]
  soma work (--suite-dir DIR | --gen FAMILY:N ...) [--serve] [-C dir]   answer verified tasks and log the outcomes
  soma sleep [--init --evals-dir DIR --base-path DIR] [--stop-after PHASE] [-C dir]   the nightly cycle
  soma learn [FILE|DIR ...] [--text TEXT | --stdin] [--name NAME] [--json] [-C dir]   content in, gated craft out
  soma learn --init --base-path DIR [-C dir]
  soma learn --serve [--port 8093] [-C dir]   local job service for a chat window (POST /v1/learn)
  soma tune init --base-path DIR | run DATA.jsonl [--set k=v ...] | estimate DATA.jsonl | serve | list | show JOB | craft JOB --step N
  soma tune reward (TASKS.jsonl --reward-cmd "CMD {rollouts} {rewards}" | --gen FAMILY:N ...) [--set k=v ...]
                                  learn from rewards: the model tries, a verifier scores, the better tries are reinforced
                                  local fine-tuning jobs: checkpoints, validation loss, early stopping, a craft at the end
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
    p = common(sub.add_parser("work", help="answer eval-format tasks; a compiler and hidden tests log the verdicts"))
    p.add_argument("--suite-dir", help="directory of task directories")
    p.add_argument("--gen", action="append", default=[], metavar="FAMILY:N", help="N fresh generated tasks of a family")
    p.add_argument("--label", default="", help="makes --gen pick different tasks (default: today's date)")
    p.add_argument("--serve", action="store_true", help="start the model server from sleep.toml instead of using models.toml")
    p = common(sub.add_parser("sleep", help="mine the day, practise, train a craft, gate it, flip or discard"))
    p.add_argument("--init", action="store_true", help="write a default sleep.toml and stop")
    p.add_argument("--evals-dir")
    p.add_argument("--base-path")
    p.add_argument("--stop-after", choices=["mine", "practice", "dataset", "train", "gate"])
    p = common(sub.add_parser("learn", help="learn dropped content: questions from a local teacher, a quick craft, a gate, a flip"))
    p.add_argument("sources", nargs="*", help="text files or folders")
    p.add_argument("--text", default="", help="pasted text to learn")
    p.add_argument("--stdin", action="store_true", help="read text to learn from standard input")
    p.add_argument("--name", default="", help="craft name (default: from the first file or the content)")
    p.add_argument("--json", action="store_true", help="print progress as JSON lines, for a GUI")
    p.add_argument("--init", action="store_true", help="write a default learn.toml and stop")
    p.add_argument("--base-path")
    p.add_argument("--serve", action="store_true", help="run the local job service instead of one run")
    p.add_argument("--port", type=int, default=8093)

    p = common(sub.add_parser("tune", help="fine-tune on a chat dataset; the best checkpoint becomes a craft"))
    p.add_argument("action", choices=["init", "run", "estimate", "reward", "serve", "list", "show", "craft"])
    p.add_argument("target", nargs="?", help="a .jsonl dataset (run, estimate) or a job id (show, craft)")
    p.add_argument("--base-path", help="init: directory of the base weights")
    p.add_argument("--python", help="init: the Python that has mlx-lm, if it is not this one")
    p.add_argument("--valid", help="run: validation .jsonl (default: a tenth of the rows is held out)")
    p.add_argument("--name", default="", help="run: name of the craft (default: tuned)")
    p.add_argument("--domain", action="append", default=[], help="run: router domain of the craft (repeatable)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="settings",
                   help="a training setting, e.g. --set n_epochs=5 --set early_stopping_patience=3; unset ones are auto")
    p.add_argument("--reward-cmd", help="reward: command that scores answers; {rollouts} and {rewards} are file paths")
    p.add_argument("--gen", action="append", default=[], metavar="FAMILY:N",
                   help="reward: N fresh eval-suite tasks of a generator family, scored by the compiler and hidden tests (needs sleep.toml)")
    p.add_argument("--val-tasks", help="reward: JSONL of tasks used only to score checkpoints (default: a tenth is held out)")
    p.add_argument("--label", default="", help="reward --gen: makes different tasks (default: today's date)")
    p.add_argument("--step", type=int, help="craft: package the checkpoint of this step instead of the best one")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8092)

    a = ap.parse_args(argv)
    from .practice import PracticeError
    from .learn import LearnError
    from .sleep import SleepError
    from .tune import TuneError
    try:
        if a.cmd == "init":
            base = {"model_id": a.base_id, "hash": a.base_hash or sc.base_hash(a.base_path)}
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
        elif a.cmd == "work":
            return _work(b, a)
        elif a.cmd == "sleep":
            from .sleep import Sleep, write_default_config
            if a.init:
                if not a.evals_dir or not a.base_path:
                    print("error: --init needs --evals-dir and --base-path", file=sys.stderr)
                    return 2
                print(f"wrote {write_default_config(b.root, evals_dir=a.evals_dir, base_path=a.base_path)}")
                return 0
            rep = Sleep(b).run(stop_after=a.stop_after)
            print(f"report: {rep['dir']}/report.json")
            return 0 if rep["outcome"] in ("promoted", "stopped", "skipped") else 3
        elif a.cmd == "learn":
            from .learn import Learn, write_default_config as write_learn_config
            if a.init:
                if not a.base_path:
                    print("error: --init needs --base-path", file=sys.stderr)
                    return 2
                print(f"wrote {write_learn_config(b.root, base_path=a.base_path)}")
                return 0
            if a.serve:
                from .learn_api import LearnService, make_server
                srv = make_server(LearnService(b), a.port)
                print(f"soma learn: listening on http://127.0.0.1:{srv.server_address[1]}/v1/learn", flush=True)
                try:
                    srv.serve_forever()
                except KeyboardInterrupt:
                    pass
                return 0
            text = a.text + ("\n\n" + sys.stdin.read() if a.stdin else "")
            kw = {}
            if a.json:
                kw = {"say": lambda *x: None, "event": lambda **ev: print(json.dumps(ev), flush=True)}
            rep = Learn(b, **kw).run(a.sources, text=text, name=a.name)
            if not a.json:
                print(f"report: {rep['dir']}/report.json")
            return 0 if rep["outcome"] == "promoted" else 3
        elif a.cmd == "tune":
            return _tune(b, a)
    except (TuneError, BundleError, sc.ContractError, ModelError, VerifierError, SleepError, LearnError, PracticeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _tune(b: Bundle, a) -> int:
    """Local fine-tuning jobs (soma.tune). `run` is the whole thing in one command; `serve` is the HTTP API."""
    from pathlib import Path

    from .tune import REWARD_SETTINGS, SETTINGS, Tune, TuneError, write_default_config

    if a.action == "init":
        if not a.base_path:
            raise TuneError("init needs --base-path DIR")
        print(f"wrote {write_default_config(b.root, base_path=a.base_path, python=a.python)}")
        return 0
    tune = Tune(b)
    if a.action == "serve":
        from .tune_api import serve
        serve(tune, a.host, a.port)
        return 0
    if a.action == "list":
        for j in tune.jobs():
            loss = f"  val {j['best_val_loss']:.4f}" if j.get("best_val_loss") is not None else ""
            print(f"{j['id']}  {j['status']:<9}  {j['suffix']}  {j['train_rows']} rows{loss}")
        return 0
    if a.action in ("show", "craft"):
        if not a.target:
            raise TuneError(f"{a.action} needs a job id")
        if a.action == "craft":
            out = tune.package(a.target, a.step)
            print(f"packaged {out}  {tune.job(a.target)['fine_tuned_model']}")
            return 0
        j = tune.job(a.target)
        print(json.dumps({k: v for k, v in j.items() if k not in ("settings",)}, indent=2))
        for c in tune.checkpoints(a.target):
            loss = "-" if c["val_loss"] is None else f"{c['val_loss']:.4f}"
            print(f"  step {c['step']:>6}  val {loss}{'  <- best' if c.get('best') else ''}")
        return 0
    known = REWARD_SETTINGS if a.action == "reward" else SETTINGS
    hp = {}
    for kv in a.settings:
        k, sep, v = kv.partition("=")
        if not sep or k not in known:
            raise TuneError(f"--set {kv}: use KEY=VALUE with a key from {', '.join(known)}")
        try:
            hp[k] = json.loads(v)
        except json.JSONDecodeError:
            hp[k] = v
    if a.action == "reward":
        return _tune_reward(b, tune, a, hp)
    if not a.target:
        raise TuneError(f"{a.action} needs a .jsonl dataset")
    train = tune.add_file(Path(a.target))
    valid = tune.add_file(Path(a.valid))["id"] if a.valid else None
    if a.action == "estimate":
        print(json.dumps(tune.estimate(train["id"], validation_file=valid, hyperparameters=hp), indent=2))
        tune.delete_file(train["id"])
        if valid:
            tune.delete_file(valid)
        return 0
    job = tune.create_job(train["id"], validation_file=valid, hyperparameters=hp, suffix=a.name, domains=a.domain)
    print(f"{job['id']}: {job['train_rows']} training rows, {job['valid_rows']} validation rows, {job['settings']['steps']} steps", flush=True)
    job = tune.run_job(job["id"])
    for e in tune.events(job["id"]):
        print(f"  {e['message']}")
    if job["status"] != "succeeded":
        return 3
    print(f"craft: {job['craft']}")
    return 0


def _tune_reward(b: Bundle, tune, a, hp: dict) -> int:
    """A reward job from a task file and any reward command, or from fresh eval-suite tasks and their verifier."""
    import shlex
    from pathlib import Path

    from .tune import TuneError
    from .util import now

    if bool(a.gen) == bool(a.target):
        raise TuneError("reward needs either TASKS.jsonl with --reward-cmd, or --gen FAMILY:N")
    if a.gen:
        from .sleep import Sleep
        sl = Sleep(b)
        hold = sl.holdout()
        out = tune.root / "tasks" / f"{a.label or now()[:10]}-{now()[11:].replace(':', '')}"
        out.mkdir(parents=True)
        made = []
        for spec in a.gen:
            fam, _, n = spec.partition(":")
            if fam not in sl.ev.families.FAMILIES:
                raise TuneError(f"no generator family {fam!r}")
            # Never a gate task, a public eval task, or a task an earlier night trained on.
            made += sl.fresh_tasks(out, fam, int(n or 1), namespace=f"reward:{a.label or now()[:10]}", hold=hold,
                                   skip_ids={r.get("task") for r in sl.pool()})
        tasks = [{"id": t.id, "messages": sl.ev.prompt.build_messages(t)} for t in made]
        cmd = [sys.executable, "-m", "soma.reward", "--evals-dir", str(sl.ev.dir), "--tasks-dir", str(out),
               "--sandbox", str(sl.cfg.practice["sandbox"]), "{rollouts}", "{rewards}"]
        val = None
    else:
        if not a.reward_cmd:
            raise TuneError("reward with a task file needs --reward-cmd")
        tasks, cmd = Path(a.target).read_text("utf-8"), shlex.split(a.reward_cmd)
        val = Path(a.val_tasks).read_text("utf-8") if a.val_tasks else None
    job = tune.create_reward_job(tasks, cmd, val_tasks=val, hyperparameters=hp, suffix=a.name, domains=a.domain)
    print(f"{job['id']}: {job['train_rows']} tasks, {job['valid_rows']} held out, {job['settings']['steps']} steps", flush=True)
    job = tune.run_job(job["id"])
    for e in tune.events(job["id"]):
        print(f"  {e['message']}")
    if job["status"] != "succeeded":
        return 3
    print(f"craft: {job['craft']}")
    return 0


def _work(b: Bundle, a) -> int:
    """Do verified tasks through the bundle's model and log every outcome. This is what `soma sleep` mines."""
    import contextlib
    import tempfile
    from pathlib import Path

    from .practice import TaskRunner
    from .sleep import Server, Sleep
    from .util import now

    if not a.suite_dir and not a.gen:
        print("error: give --suite-dir DIR or --gen FAMILY:N", file=sys.stderr)
        return 2
    sl = Sleep(b)
    hold = sl.holdout()
    with contextlib.ExitStack() as stack:
        tasks = []
        if a.suite_dir:
            tasks += [t for t in sl.ev.task.load_suite(Path(a.suite_dir)) if not sl.held_out({"id": t.id, "digest": t.digest()}, hold)]
        if a.gen:
            out = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="soma-work-")))
            for spec in a.gen:
                fam, _, n = spec.partition(":")
                if fam not in sl.ev.families.FAMILIES:
                    print(f"error: no generator family {fam!r}", file=sys.stderr)
                    return 2
                tasks += sl.fresh_tasks(out, fam, int(n or 1), namespace=f"work:{a.label or now()[:10]}", hold=hold)
        models = None
        if a.serve:
            srv = stack.enter_context(Server(sl.cfg, adapter=sl.incumbent_adapter(), log_path=sl.root / "server-work.log"))
            models = srv.router()
        runner = TaskRunner(Soma(b, models), sl.ev, max_tokens=int(sl.cfg.practice["max_tokens"]),
                            sandbox=sl.cfg.practice["sandbox"], session=f"work-{now()}")
        res = runner.work(tasks, progress=lambda r: print(f"{'PASS' if r.passed else 'FAIL'} {r.task_id} {r.failure or ''}", flush=True))
    print(f"{sum(r.passed for r in res)}/{len(res)} passed; outcomes are in the experience log")
    return 0


if __name__ == "__main__":
    sys.exit(main())

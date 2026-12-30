# SPDX-License-Identifier: GPL-3.0-or-later
"""soma: manage a .soma bundle.

  soma init <dir> --name NAME --base-id ID (--base-path DIR | --base-hash HASH) [--quantization Q]
  soma status [-C dir]            active epoch, crafts, critic, organs, plasticity, last flips
  soma verify [-C dir]            full integrity check of the active epoch
  soma promote <craft-dir> --verifier "CMD {endpoint} {out}" (--baseline URL | --baseline-report FILE) --candidate URL [-C dir]
  soma rollback [--to N] [-C dir]
  soma ask "prompt" [--best-of N] [-C dir]
  soma log [-n 20] [-C dir]
  soma work (--suite-dir DIR | --gen FAMILY:N ...) [--serve] [-C dir]   answer verified tasks and log the outcomes
  soma sleep [--init --evals-dir DIR --base-path DIR] [--stop-after PHASE] [-C dir]   the nightly cycle
  soma critic status|calibrate [-C dir]
  soma plasticity status|graph|replay|reset [-C dir]
  soma organs list [-C dir]
  soma demo [--dir PATH]
  soma serve [-C dir] [--host 127.0.0.1] [--port 8088]
  soma daemon [-C dir] [--max-cycles N]
  soma report [-C dir] [--out PATH] [--title TITLE]
  soma burnin --model-path PATH [--work-dir DIR] [--n-prompts 2] [--best-of 2] [--max-tokens 48]
  soma audit [-C dir] [--craft DIR]
  soma lineage [-C dir] [--out FILE]
  soma snapshot export|import
  soma benchmark [--out-dir DIR]
  soma learn [FILE|DIR ...] [--text TEXT | --stdin] [--name NAME] [--json] [-C dir]   content in, gated craft out
  soma learn --init --base-path DIR [-C dir]
  soma learn --serve [--port 8093] [-C dir]   local job service for a chat window (POST /v1/learn)
  soma ingest-polyamour TRACES.jsonl --out REPAIRS.jsonl
  soma tune init --base-path DIR | run DATA.jsonl [--set k=v ...] | estimate DATA.jsonl | serve | list | show JOB | craft JOB --step N
  soma tune reward (TASKS.jsonl --reward-cmd "CMD {rollouts} {rewards}" | --gen FAMILY:N ...) [--set k=v ...]
                                  learn from rewards: the model tries, a verifier scores, the better tries are reinforced
                                  local fine-tuning jobs: checkpoints, validation loss, early stopping, a craft at the end
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soma_contract as sc

from .bundle import Bundle, BundleError
from .crafts import load_crafts, load_trigger_vec
from .critic import WorldModelCritic
from .experience import ExperienceLog
from .models import ModelError
from .orchestrator import Soma
from .plasticity import PlasticityStore
from .verify import CommandVerifier, VerifierError


class UsageError(Exception):
    """Command-line usage error: prints a clean message and exits with status 2."""


def _parse_gen_spec(spec: str) -> tuple[str, int]:
    fam, sep, raw_n = spec.partition(":")
    fam = fam.strip()
    if not fam:
        raise UsageError(f"invalid --gen spec {spec!r}: expected FAMILY:N")
    if not sep:
        return fam, 1
    try:
        n = int(raw_n)
    except (TypeError, ValueError):
        raise UsageError(f"invalid --gen spec {spec!r}: N must be an integer >= 1") from None
    if n < 1:
        raise UsageError(f"invalid --gen spec {spec!r}: N must be >= 1")
    return fam, n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="soma", description="Manage a .soma bundle")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("-C", "--bundle", default=".", help="bundle directory (default: current directory)")
        return p

    p = sub.add_parser("ingest-polyamour", help="check Polyamour repair receipts and emit soma tune data")
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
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
    p.add_argument("--best-of", type=int, default=1, help="generate N candidates and rerank with the World-Model Critic")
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

    p_critic = sub.add_parser("critic", help="inspect or calibrate the Tier 1 World-Model Critic")
    sub_critic = p_critic.add_subparsers(dest="critic_cmd", required=True)
    common(sub_critic.add_parser("status"))
    p_ccal = common(sub_critic.add_parser("calibrate"))
    p_ccal.add_argument("--epochs", type=int, default=15)

    p_plast = sub.add_parser("plasticity", help="inspect or reset Tier 3 live plasticity state")
    sub_plast = p_plast.add_subparsers(dest="plasticity_cmd", required=True)
    common(sub_plast.add_parser("status"))
    p_pgraph = common(sub_plast.add_parser("graph"))
    p_pgraph.add_argument("--max-nodes", type=int, default=16)
    p_preplay = common(sub_plast.add_parser("replay"))
    p_preplay.add_argument("-n", type=int, default=20)
    p_preplay.add_argument("--min-surprise", type=float, default=0.0)
    p_preset = common(sub_plast.add_parser("reset"))
    p_preset.add_argument("--all", action="store_true", help="also clear surprise_replay.jsonl")

    p_organs = sub.add_parser("organs", help="inspect mounted Tier 2 EGM organs")
    sub_organs = p_organs.add_subparsers(dest="organs_cmd", required=True)
    common(sub_organs.add_parser("list"))

    p_demo = sub.add_parser("demo", help="run the end-to-end bundle demo")
    p_demo.add_argument("--dir", default=None, help="directory in which to create the demo bundle")

    p_serve = common(sub.add_parser("serve", help="launch the live Soma HTTP server"))
    p_serve.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8088, help="bind port (default: 8088)")
    p_serve.add_argument("--token", default=None, help="optional Bearer API token (default: $SOMA_SERVER_TOKEN)")

    p_daemon = common(sub.add_parser("daemon", help="run the background verification and discovery daemon"))
    p_daemon.add_argument("--max-cycles", type=int, default=None, help="maximum cycles to run")

    p_report = common(sub.add_parser("report", help="generate the ApexLM-style Markdown R&D report (REPORT.md)"))
    p_report.add_argument("--out", default=None, help="output path (default: <bundle>/rsi/REPORT.md)")
    p_report.add_argument("--title", default="Soma Autonomous R&D Report", help="report title")

    p_burnin = sub.add_parser("burnin", help="run the live MLX 4-tier burn-in benchmark")
    p_burnin.add_argument("--model-path", required=True, help="path to local MLX model directory")
    p_burnin.add_argument("--work-dir", default=None, help="working directory for burn-in artifacts")
    p_burnin.add_argument("--n-prompts", type=int, default=2, help="number of burn-in prompts (default: 2)")
    p_burnin.add_argument("--best-of", type=int, default=2, help="Best-of-N candidate count (default: 2)")
    p_burnin.add_argument("--max-tokens", type=int, default=48, help="max generation tokens (default: 48)")

    p_bench = sub.add_parser("benchmark", help="run the subsystem benchmark suite and scorecard")
    p_bench.add_argument("--out-dir", default=None, help="optional directory for grand_benchmark.json & GRAND_SCORECARD.md")

    p_audit = common(sub.add_parser("audit", help="run the adversarial red-team & safety audit on a bundle"))
    p_audit.add_argument("--craft", default=None, help="optional candidate craft directory to audit")

    p_lineage = common(sub.add_parser("lineage", help="verify epoch lineage and export Merkle provenance"))
    p_lineage.add_argument("--out", default=None, help="optional path to write merkle provenance JSON")

    p_snap = sub.add_parser("snapshot", help="export or import a portable BLAKE3-verified .soma-pack archive")
    sub_snap = p_snap.add_subparsers(dest="snap_cmd", required=True)
    p_snap_exp = common(sub_snap.add_parser("export"))
    p_snap_exp.add_argument("out_file", help="destination .soma-pack file")
    p_snap_imp = sub_snap.add_parser("import")
    p_snap_imp.add_argument("pack_file", help="source .soma-pack file")
    p_snap_imp.add_argument("dest_dir", help="destination bundle directory")

    a = ap.parse_args(argv)
    from .practice import PracticeError
    from .learn import LearnError
    from .sleep import SleepError
    from .tune import TuneError
    try:
        if a.cmd == "ingest-polyamour":
            from .polyamour import ingest
            print(json.dumps(ingest(a.source, a.out), sort_keys=True))
            return 0
        if a.cmd == "init":
            base = {"model_id": a.base_id, "hash": a.base_hash or sc.base_hash(a.base_path)}
            if a.quantization:
                base["quantization"] = a.quantization
            b = Bundle.init(a.dir, name=a.name, base=base)
            print(f"created {b.root} at epoch 0, base {base['hash']}")
            return 0
        if a.cmd == "demo":
            from .demo_living import format_living_demo_report, run_living_demo

            summary = run_living_demo(Path(a.dir) if a.dir else None)
            print(format_living_demo_report(summary))
            return 0 if summary["passed"] else 1
        if a.cmd == "burnin":
            from .burnin import run_mlx_burnin

            rep = run_mlx_burnin(
                Path(a.model_path),
                work_dir=Path(a.work_dir) if a.work_dir else None,
                n_prompts=a.n_prompts,
                best_of_n=a.best_of,
                max_tokens=a.max_tokens,
            )
            bare_pr = rep.get("bare", {}).get("pass_rate", 0.0)
            bon_pr = rep.get("critic", {}).get("best_of_n_pass_rate", 0.0)
            loss_drop = rep.get("critic", {}).get("loss_drop", 0.0)
            organ_acc = rep.get("organ", {}).get("egm_clamp_accuracy", 0.0)
            print(f"burnin   {'PASS' if rep.get('passed') else 'FAIL'}  model={rep.get('model_name', '?')}  backend={rep.get('backend', '?')}")
            print(f"bare     pass_rate={bare_pr:.2f} -> best_of_n={bon_pr:.2f}  critic_loss_drop={loss_drop:.4f}  organ_clamp_acc={organ_acc:.2f}")
            if rep.get("report_path"):
                print(f"report   {rep['report_path']}")
            return 0 if rep.get("passed") else 1
        if a.cmd == "benchmark":
            from .grand_benchmark import format_grand_scorecard, run_grand_benchmark

            rep = run_grand_benchmark(Path(a.out_dir) if a.out_dir else None)
            print(format_grand_scorecard(rep))
            return 0 if rep.get("all_passed") else 1
        if a.cmd == "snapshot" and a.snap_cmd == "import":
            from .snapshot import import_soma_pack

            res = import_soma_pack(Path(a.pack_file), Path(a.dest_dir))
            print(json.dumps(res, ensure_ascii=False))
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
            _print_living_status(b, e)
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
            if a.best_of > 1:
                r, _ = Soma(b).respond_best_of_n(a.prompt, n=a.best_of, role=a.role)
            else:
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
        elif a.cmd == "critic":
            return _critic(b, a)
        elif a.cmd == "plasticity":
            return _plasticity(b, a)
        elif a.cmd == "organs":
            return _organs(b, a)
        elif a.cmd == "serve":
            return _serve(b, a)
        elif a.cmd == "daemon":
            return _daemon(b, a)
        elif a.cmd == "report":
            return _report(b, a)
        elif a.cmd == "audit":
            from .redteam import SomaSafetyAuditor

            res = SomaSafetyAuditor().full_audit(b, candidate_craft=Path(a.craft) if a.craft else None)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res["passed"] else 3
        elif a.cmd == "lineage":
            from .lineage import LineageGraph

            lg = LineageGraph.build_from_bundle(b)
            ok, errs = lg.verify_acyclic_and_linked()
            prov = lg.export_merkle_provenance(Path(a.out) if a.out else None)
            print(f"lineage  {'OK' if ok else 'BROKEN'}  merkle_root={prov['merkle_root']}  epochs={len(lg.epochs)}  crafts={len(lg.crafts)}")
            for err in errs:
                print(f"error    {err}", file=sys.stderr)
            return 0 if ok else 3
        elif a.cmd == "snapshot" and a.snap_cmd == "export":
            from .snapshot import export_soma_pack

            res = export_soma_pack(b, Path(a.out_file))
            print(json.dumps(res, ensure_ascii=False))
            return 0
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
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ImportError as e:
        print(
            f"error: missing optional dependency: {e}. "
            "Install the package's optional extras or the missing module and retry.",
            file=sys.stderr,
        )
        return 1
    except (TuneError, BundleError, sc.ContractError, ModelError, VerifierError, SleepError, LearnError, PracticeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _print_living_status(b: Bundle, e: dict) -> None:
    """Print compact status lines for Tier 1 critic, Tier 2 organs, and Tier 3 plasticity when present."""
    wm = b.root / "world_model"
    if (wm / "critic.npz").is_file() and (wm / "world.toml").is_file():
        c = WorldModelCritic.load(wm)
        state = "calibrated" if c.calibration_runs > 0 else "ready"
        print(f"critic   {state}  runs={c.calibration_runs}  samples={c.calibration_samples}  obs={c.observations}")
    if e.get("crafts"):
        organs = [c for c in load_crafts(b, e, verify=False) if c.kind == "organ"]
        if organs:
            print(f"organs   {len(organs)}  ({', '.join(o.name for o in organs)})")
    pdir = b.root / "plasticity"
    if pdir.is_dir():
        pl = PlasticityStore.load(pdir)
        n_notes = len(pl.scratchpad.notes)
        n_nodes = len(pl.graph.nodes)
        n_replay = len(pl.read_surprise_replay())
        if n_notes or n_nodes or n_replay:
            print(f"plasticity  notes={n_notes}  graph_nodes={n_nodes}  replay={n_replay}")


def _critic(b: Bundle, a) -> int:
    wm = b.root / "world_model"
    if a.critic_cmd == "status":
        has_saved = (wm / "critic.npz").is_file() and (wm / "world.toml").is_file()
        c = WorldModelCritic.load(wm) if has_saved else WorldModelCritic()
        state = "calibrated" if c.calibration_runs > 0 else ("ready" if has_saved else "uncalibrated")
        print(f"critic   {state}")
        print(f"runs     {c.calibration_runs}")
        print(f"samples  {c.calibration_samples}")
        print(f"obs      {c.observations}  passes={c.observed_passes}  mean_surprise={c.mean_surprise:.4f}")
        return 0
    if a.critic_cmd == "calibrate":
        from .sleep import calibrate_critic_from_experience

        rows = []
        for turn, verdict in ExperienceLog(b.root / "experience").verified_turns():
            td = turn.get("data", {})
            vd = verdict.get("data", {})
            rows.append({
                "prompt": td.get("prompt", ""),
                "response": td.get("response", ""),
                "passed": bool(vd.get("passed", False)),
                "failure_mode": str(vd.get("failure_mode") or ""),
            })
        metrics = calibrate_critic_from_experience(b.root, rows, epochs=a.epochs)
        if metrics["n_samples"] == 0:
            print("no samples to calibrate")
            return 0
        print(
            f"calibrated: n={metrics['n_samples']}  "
            f"loss={metrics['loss_before']:.4f} -> {metrics['loss_after']:.4f}  "
            f"acc={metrics['accuracy']:.4f}"
        )
        return 0
    return 2


def _plasticity(b: Bundle, a) -> int:
    pl = PlasticityStore.load(b.root / "plasticity")
    if a.plasticity_cmd == "status":
        replay = pl.read_surprise_replay()
        tension_nodes = pl.graph.high_tension_subgraph(max_nodes=len(pl.graph.nodes) or 1)["nodes"]
        print(f"notes    {len(pl.scratchpad.notes)}")
        print(f"graph    {len(pl.graph.nodes)} nodes, {len(pl.graph.edges)} edges, {len(tension_nodes)} high-tension")
        print(f"replay   {len(replay)} entries")
        priorities = pl.curiosity_priorities()
        if priorities:
            top = ", ".join(f"{cat}={score:.2f}" for cat, score in priorities[:5])
            print(f"curiosity  {top}")
        return 0
    if a.plasticity_cmd == "graph":
        ctx = pl.graph.format_context(max_nodes=a.max_nodes)
        if ctx:
            print(ctx)
        elif pl.graph.nodes:
            print("Relational graph nodes (no active tension):")
            for n in list(pl.graph.nodes.values())[:a.max_nodes]:
                print(f"- [{n['kind']}] {n['id']} energy={n['energy']:.2f}")
        else:
            print("graph is empty")
        return 0
    if a.plasticity_cmd == "replay":
        recs = pl.read_surprise_replay(min_surprise=a.min_surprise)[-a.n:]
        if not recs:
            print("no surprise replay entries")
            return 0
        for r in recs:
            print(json.dumps(r, ensure_ascii=False))
        return 0
    if a.plasticity_cmd == "reset":
        pl.scratchpad.reset()
        pl.graph.nodes.clear()
        pl.graph._edges.clear()
        pl.save()
        if a.all and pl.replay_path.is_file():
            pl.replay_path.unlink()
            print("plasticity reset (fast weights, relational graph, and surprise replay cleared)")
        else:
            print("plasticity reset (fast weights and relational graph cleared)")
        return 0
    return 2


def _organs(b: Bundle, a) -> int:
    if a.organs_cmd == "list":
        organs = [c for c in load_crafts(b, verify=False) if c.kind == "organ"]
        if not organs:
            print("no organs mounted")
            return 0
        for o in organs:
            meta = o.doc.get("organ", {})
            has_tv = "yes" if load_trigger_vec(o) is not None else "no"
            print(
                f"organ    {o.name} {o.version}  {o.mount}  "
                f"arch={meta.get('architecture', '?')}  verifier={meta.get('verifier', '?')}  "
                f"trigger={has_tv}  {o.hash[:19]}…"
            )
        return 0
    return 2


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
        specs = [_parse_gen_spec(spec) for spec in a.gen]
        from .sleep import Sleep
        sl = Sleep(b)
        for fam, _n in specs:
            if fam not in sl.ev.families.FAMILIES:
                raise UsageError(f"no generator family {fam!r}")
        hold = sl.holdout()
        out = tune.root / "tasks" / f"{a.label or now()[:10]}-{now()[11:].replace(':', '')}"
        out.mkdir(parents=True)
        made = []
        for fam, n in specs:
            # Never a gate task, a public eval task, or a task an earlier night trained on.
            made += sl.fresh_tasks(out, fam, n, namespace=f"reward:{a.label or now()[:10]}", hold=hold,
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
    gen_specs = [_parse_gen_spec(spec) for spec in a.gen]
    sl = Sleep(b)
    for fam, _n in gen_specs:
        if fam not in sl.ev.families.FAMILIES:
            raise UsageError(f"no generator family {fam!r}")
    hold = sl.holdout()
    with contextlib.ExitStack() as stack:
        tasks = []
        if a.suite_dir:
            tasks += [t for t in sl.ev.task.load_suite(Path(a.suite_dir)) if not sl.held_out({"id": t.id, "digest": t.digest()}, hold)]
        if gen_specs:
            out = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="soma-work-")))
            for fam, n in gen_specs:
                tasks += sl.fresh_tasks(out, fam, n, namespace=f"work:{a.label or now()[:10]}", hold=hold)
        models = None
        if a.serve:
            srv = stack.enter_context(Server(sl.cfg, adapter=sl.incumbent_adapter(), log_path=sl.root / "server-work.log"))
            models = srv.router()
        runner = TaskRunner(Soma(b, models), sl.ev, max_tokens=int(sl.cfg.practice["max_tokens"]),
                            sandbox=sl.cfg.practice["sandbox"], session=f"work-{now()}")
        res = runner.work(tasks, progress=lambda r: print(f"{'PASS' if r.passed else 'FAIL'} {r.task_id} {r.failure or ''}", flush=True))
    print(f"{sum(r.passed for r in res)}/{len(res)} passed; outcomes are in the experience log")
    return 0


def _serve(b: Bundle, a) -> int:
    from .server_v2 import make_living_server_v2

    srv = make_living_server_v2(b, host=a.host, port=a.port, api_token=getattr(a, "token", None))
    print(f"serving  {b.root}  url={srv.base_url}  (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
        try:
            srv.shutdown()
        except Exception:
            pass
        srv.server_close()
    return 0


def _daemon(b: Bundle, a) -> int:
    from .daemon import HomeostaticDaemon

    summary = HomeostaticDaemon(Soma(b)).run(max_cycles=a.max_cycles)
    print(json.dumps(summary, indent=2, default=str))
    return 0


def _load_bundle_rsi_scores(bundle_root: Path) -> dict[str, float] | None:
    p = bundle_root / "rsi" / "rsi_index.json"
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    out: dict[str, float] = {}
    if isinstance(data.get("composite_index"), (int, float)) and not isinstance(data.get("composite_index"), bool):
        out["composite"] = float(data["composite_index"])
    pillars = data.get("pillars")
    if isinstance(pillars, dict):
        for k, v in pillars.items():
            if isinstance(v, dict) and isinstance(v.get("index_score"), (int, float)) and not isinstance(v.get("index_score"), bool):
                out[str(k)] = float(v["index_score"])
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                out[str(k)] = float(v)
    if out:
        return out
    flat = {
        str(k): float(v)
        for k, v in data.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    return flat or None


def _report(b: Bundle, a) -> int:
    from .research_report import generate_research_report

    rsi_scores = _load_bundle_rsi_scores(b.root)
    res = generate_research_report(
        b.root,
        title=a.title,
        rsi_scores=rsi_scores,
        out_path=Path(a.out) if a.out else None,
    )
    st = res["stats"]
    print(f"report   {res['report_path']}")
    print(
        f"stats    iterations={st['iterations_run']}  accepted={st['accepted_count']}  "
        f"overfit_blocked={st['overfit_blocked_count']}  errors={st['error_count']}  "
        f"net_locked_delta={st['net_locked_delta']:+.4f}"
    )
    if st.get("composite_rsi_index") is not None:
        print(f"rsi      composite={st['composite_rsi_index']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

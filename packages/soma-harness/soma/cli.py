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

    p_demo = sub.add_parser("demo", help="run the 4-tier living organism end-to-end demo")
    p_demo.add_argument("--dir", default=None, help="directory in which to create the demo bundle")

    p_serve = common(sub.add_parser("serve", help="launch the live Soma HTTP server"))
    p_serve.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8088, help="bind port (default: 8088)")

    p_daemon = common(sub.add_parser("daemon", help="run the autonomous homeostatic curiosity daemon"))
    p_daemon.add_argument("--max-cycles", type=int, default=None, help="maximum curiosity cycles to run")

    p_report = common(sub.add_parser("report", help="generate the ApexLM-style Markdown R&D report (REPORT.md)"))
    p_report.add_argument("--out", default=None, help="output path (default: <bundle>/rsi/REPORT.md)")
    p_report.add_argument("--title", default="Soma Autonomous R&D Report", help="report title")

    p_burnin = sub.add_parser("burnin", help="run the live MLX 4-tier burn-in benchmark")
    p_burnin.add_argument("--model-path", required=True, help="path to local MLX model directory")
    p_burnin.add_argument("--work-dir", default=None, help="working directory for burn-in artifacts")
    p_burnin.add_argument("--n-prompts", type=int, default=2, help="number of burn-in prompts (default: 2)")
    p_burnin.add_argument("--best-of", type=int, default=2, help="Best-of-N candidate count (default: 2)")
    p_burnin.add_argument("--max-tokens", type=int, default=48, help="max generation tokens (default: 48)")

    p_bench = sub.add_parser("benchmark", help="run the live 40-wave Apple Silicon Grand Benchmark & RSI Scorecard")
    p_bench.add_argument("--out-dir", default=None, help="optional directory for grand_benchmark.json & GRAND_SCORECARD.md")

    p_audit = common(sub.add_parser("audit", help="run the adversarial red-team & safety audit on a bundle"))
    p_audit.add_argument("--craft", default=None, help="optional candidate craft directory to audit")

    p_lineage = common(sub.add_parser("lineage", help="verify phylogenetic lineage and export Merkle provenance"))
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
    from .sleep import SleepError
    try:
        if a.cmd == "init":
            base = {"model_id": a.base_id, "hash": a.base_hash or sc.tree_hash(a.base_path)}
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
    except (BundleError, sc.ContractError, ModelError, VerifierError, SleepError, PracticeError, OSError) as e:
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


def _serve(b: Bundle, a) -> int:
    from .server import make_living_server

    srv = make_living_server(b, host=a.host, port=a.port)
    print(f"serving  {b.root}  url={srv.base_url}  (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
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

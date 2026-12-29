"""Quality gate: measure the current model (plus adapter) and stop the run if it misses a threshold.

Built-in metrics come from the calibration valid split: perplexity, and KL / top-1 agreement
against the teacher dump. `suite` serves the model (mlx_lm or Zebra) and runs the shared coding eval
suite (`evals: smoke`) or any command that writes a soma.eval_report; the report's content hash goes
into the gate's metrics and from there into the craft and its receipt. `eval_cmd` is a bare exit-code
verifier.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import mlx.core as mx

from .. import ops
from ..data import fingerprint, heldout_fingerprint
from ..runner import GateFailed


def check(cfg, metrics: dict, baseline: dict | None) -> list[str]:
    """Reasons the gate fails (empty list means pass). Pure function, no MLX."""
    fails = []
    if baseline is not None and "ppl" in metrics:
        metrics["ppl_ratio"] = metrics["ppl"] / baseline["ppl"]
    if baseline is not None and "heldout_ppl" in metrics and "heldout_ppl" in baseline:
        metrics["heldout_ppl_ratio"] = metrics["heldout_ppl"] / baseline["heldout_ppl"]

    def need(name):
        if name not in metrics:
            fails.append(f"{name} is required by a threshold but was not measured")
            return None
        return metrics[name]

    if cfg.max_kl is not None and (v := need("kl")) is not None and v > cfg.max_kl:
        fails.append(f"kl {v:.4f} > max_kl {cfg.max_kl}")
    if cfg.min_top1_agreement is not None and (v := need("top1_agreement")) is not None:
        if v < cfg.min_top1_agreement:
            fails.append(f"top1_agreement {v:.4f} < min {cfg.min_top1_agreement}")
    if cfg.max_ppl is not None and (v := need("ppl")) is not None and v > cfg.max_ppl:
        fails.append(f"ppl {v:.3f} > max_ppl {cfg.max_ppl}")
    if cfg.max_ppl_ratio is not None:
        if baseline is None:
            fails.append("max_ppl_ratio needs `baseline: <earlier gate id>`")
        elif (v := need("ppl")) is not None:
            ratio = v / baseline["ppl"]
            if ratio > cfg.max_ppl_ratio:
                fails.append(f"ppl_ratio {ratio:.4f} > max {cfg.max_ppl_ratio}")
    if "eval_cmd_exit" in metrics and metrics["eval_cmd_exit"] != 0:
        fails.append(f"eval_cmd exited {metrics['eval_cmd_exit']}")
    return fails


def check_suite(cfg, metrics: dict, baseline: dict | None) -> list[str]:
    """The contract's gate rule on `suite/...` metrics (higher is better). Pure function."""
    suite = cfg.suite
    if not suite.run:
        return check_code_nll(suite, metrics, baseline)
    cand = {k[6:]: v for k, v in metrics.items() if k.startswith("suite/")}
    if suite.primary_metric not in cand:
        return [f"suite did not report {suite.primary_metric!r}"]
    fails = []
    if suite.min_score is not None and cand[suite.primary_metric] < suite.min_score:
        fails.append(f"suite {suite.primary_metric} {cand[suite.primary_metric]:.3f} < min_score {suite.min_score}")
    base = {k[6:]: v for k, v in (baseline or {}).items() if k.startswith("suite/")}
    if base:
        delta = cand[suite.primary_metric] - base.get(suite.primary_metric, 0.0)
        if delta < suite.min_delta:
            fails.append(f"suite {suite.primary_metric} changed by {delta:+.3f}, needs at least {suite.min_delta:+.3f}")
        for name, b in base.items():
            if name == suite.primary_metric:
                continue
            if name not in cand:
                fails.append(f"suite metric {name!r} is missing from the candidate")
            elif b - cand[name] > suite.max_regression:
                fails.append(f"suite {name} dropped by {b - cand[name]:.3f} (max {suite.max_regression})")
    elif suite.min_score is None:
        fails.append("suite needs `min_score`, or a `baseline` gate that also ran the suite")
    return fails + check_code_nll(suite, metrics, baseline)


def check_code_nll(suite, metrics: dict, baseline: dict | None) -> list[str]:
    """`max_code_nll_ratio` (and the `code_nll_ratio` metric). Pure function."""
    fails = []
    if baseline and "code_nll" in metrics and "code_nll" in baseline:
        metrics["code_nll_ratio"] = metrics["code_nll"] / baseline["code_nll"]
    if suite.max_code_nll_ratio is not None:
        if "code_nll" not in metrics:
            fails.append("code_nll was not measured")
        elif not baseline or "code_nll" not in baseline:
            fails.append("max_code_nll_ratio needs a `baseline` gate that also measured code_nll")
        elif (r := metrics["code_nll_ratio"]) > suite.max_code_nll_ratio:
            fails.append(f"code_nll_ratio {r:.4f} > max {suite.max_code_nll_ratio}")
    return fails


def server_argv(server, model_path: str, adapter: str | None, port: int, think: bool | None = None) -> list[str]:
    """The command that serves the model over an OpenAI-compatible API (see SuiteConfig.server)."""
    subs = {"model": model_path, "port": str(port), "adapter": adapter or ""}
    if os.environ.get("FNORDS_SERVER"):
        return [a.format(**subs) for a in os.environ["FNORDS_SERVER"].split()]
    if isinstance(server, list):
        return [a.format(**subs) for a in server]
    if server == "zebra":
        argv = [os.environ.get("ZEBRA_BIN", "zebra"), "serve", model_path]
        if think is False:
            argv.append("--no-think")
        if adapter:
            # The eval runner names no crafts, so mount the adapter for every request.
            argv += ["--craft", f"recovery={adapter}", "--mount", "recovery"]
        return argv + ["--port", str(port)]
    argv = [sys.executable, "-m", "mlx_lm", "server", "--model", model_path]
    if think is not None:
        argv += ["--chat-template-args", json.dumps({"enable_thinking": think})]
    argv += ["--port", str(port)]
    if adapter:
        argv += ["--adapter-path", adapter]
    return argv


def find_soma_eval() -> Path:
    """The eval runner: `SOMA_EVALS` (the evals/ dir or its soma-eval script), else evals/soma-eval
    in the working directory or a parent, else next to this source checkout."""
    env = os.environ.get("SOMA_EVALS")
    if env:
        p = Path(env)
        p = p / "soma-eval" if p.is_dir() else p
        if not p.is_file():
            raise RuntimeError(f"SOMA_EVALS={env} does not point at evals/ or evals/soma-eval")
        return p
    for d in [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]:
        if (d / "evals" / "soma-eval").is_file():
            return d / "evals" / "soma-eval"
    raise RuntimeError("suite: evals/soma-eval not found; set SOMA_EVALS to the evals/ directory of xirtus/soma")


def suite_cmd(suite) -> list[str]:
    """`suite.cmd`, or the soma eval runner's command for `evals: smoke|full`."""
    if suite.cmd:
        return list(suite.cmd)
    argv = [sys.executable, str(find_soma_eval()), "run"]
    if suite.evals == "smoke":
        argv.append("--smoke")
    return argv + ["--jobs", str(suite.jobs), "--max-tokens", str(suite.max_tokens), "--endpoint", "{endpoint}",
                   "--model", "{model}", "--out", "{out}", "--seed", "{seed}"]


def has_signal(metrics: dict, baseline: dict | None) -> bool:
    """False when every suite metric is 0 for the candidate and the baseline: the suite cannot tell
    them apart, so a pass on it means nothing (and no receipt is written from it)."""
    vals = [v for m in (metrics, baseline or {}) for k, v in m.items() if k.startswith("suite/")]
    return any(isinstance(v, (int, float)) and v > 0 for v in vals)


@contextlib.contextmanager
def serve(argv: list[str], port: int, startup_seconds: int, log: Path):
    """Start the model server and yield its OpenAI-compatible base URL once `/v1/models` answers."""
    with open(log, "wb") as err:
        proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=err, stdin=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}/v1"

    def tail():
        return log.read_text(errors="replace")[-400:] if log.exists() else ""

    try:
        deadline = time.time() + startup_seconds
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"model server {argv} exited with code {proc.returncode} before it was ready: {tail()}")
            try:
                urllib.request.urlopen(url + "/models", timeout=2).close()
                break
            except OSError:
                if time.time() > deadline:
                    raise RuntimeError(f"model server {argv} was not ready after {startup_seconds}s: {tail()}") from None
                time.sleep(0.5)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


def suite_model_name(suite, model_path: str) -> str:
    """The model name passed to a suite command.

    mlx_lm.server applies ``--adapter-path`` only to the name ``default_model``;
    any other name (including a custom suite.cmd) reloads the unadapted base.
    """
    if suite.server == "mlx_lm" and not os.environ.get("FNORDS_SERVER"):
        return "default_model"
    return model_path


def run_suite(suite, model_path: str, adapter: str | None, out: Path, seed: int) -> dict:
    """Run the suite against the served model. Returns {'suite/<metric>': value, ...}, the suite's id
    and hash, and `eval_report_hash`: the report's content hash, the one a receipt names.

    A non-zero exit or a missing report is an infrastructure error, never a score of zero.
    """
    import soma_contract as sc

    out.unlink(missing_ok=True)
    argv = server_argv(suite.server, model_path, adapter, suite.port, suite.think)
    # mlx_lm.server loads whatever model a request names, and applies --adapter-path only to the
    # name "default_model": the model path would be scored without its adapter. Custom suite.cmd
    # runs still get "default_model" when the server is mlx_lm.
    name = suite_model_name(suite, model_path)
    with serve(argv, suite.port, suite.startup_seconds, out.with_suffix(".server.log")) as endpoint:
        subs = {"endpoint": endpoint, "model": name, "out": str(out), "seed": str(seed)}
        cmd = [a.format(**subs) for a in suite_cmd(suite)]
        proc = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"suite command failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
    report = json.loads(out.read_text())
    metrics = {f"suite/{k}": v for k, v in report["metrics"].items()}
    metrics.update(build_rate(report))
    suite_meta = report.get("suite", {})
    return metrics | {
        "suite_id": suite_meta.get("id", ""),
        "suite_hash": suite_meta.get("hash", ""),
        "eval_report_hash": sc.content_hash(report),
    }


def build_rate(report: dict) -> dict:
    """`suite/build_rate`: share of tasks whose patch compiled (passed or failed only on tests),
    from the soma eval runner's report. A finer signal than pass_rate for models that pass nothing."""
    ext = report.get("ext", {}).get("soma_evals", {})
    total = ext.get("total") or report.get("suite", {}).get("tasks")
    if not total or "failures" not in ext:
        return {}
    built = ext.get("passed", 0) + ext["failures"].get("test_failed", 0)
    return {"suite/build_rate": built / total}


def code_nll(suite, model, tokenizer, out: Path | None = None) -> dict:
    """Loss of the model (with its adapter) on the suite's reference fixes, prompted as the runner does.
    Per-task rows go to `out` (code_nll.json in the gate's directory)."""
    import importlib.util

    path = find_soma_eval().parent / "reports" / "solution_nll.py"
    spec = importlib.util.spec_from_file_location("soma_solution_nll", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.score(model, tokenizer, mod.select_tasks(smoke=suite.evals == "smoke"), think=suite.think)
    if out is not None:
        out.write_text(json.dumps(res, indent=1))
    return {"code_nll": res["mean_nll"], "code_nll_tokens": res["tokens"]}


def run_eval_cmd(cmd: list[str], model: str, adapter: str | None) -> dict:
    argv = [a.format(model=model, adapter=adapter or "") for a in cmd]
    proc = subprocess.run(argv, capture_output=True, text=True)
    out = {"eval_cmd_exit": proc.returncode}
    lines = proc.stdout.strip().splitlines()
    if lines:
        try:
            out["eval_cmd_result"] = json.loads(lines[-1])
        except json.JSONDecodeError:
            pass
    return out


def run(ctx, plan) -> dict:
    cfg, data_cfg, seed = plan.stage, ctx.recipe.data, ctx.recipe.seed
    model_path = ctx.model_path(plan.model)
    adapter = ctx.result(plan.adapter).get("adapter") if plan.adapter else None
    model, tokenizer, _ = ops.load_model(model_path, adapter_path=adapter)
    train, valid = ctx.data(tokenizer)
    teacher = None
    if plan.teacher:
        teacher = ops.Teacher(ctx.result(plan.teacher)["targets"])
        teacher.check(fingerprint(train, valid, data_cfg, seed))

    test = ctx.test_data(tokenizer)
    split = "test" if test and (teacher is None or teacher.meta["batches"].get("test")) else "valid"
    metrics = ops.evaluate(model, test if split == "test" else valid, data_cfg, seed, teacher, split)
    metrics["eval_split"] = split  # "valid" means no held-out data: recovery was tuned on what is scored here
    held = ctx.heldout_data(tokenizer)
    if held:
        if teacher is not None and teacher.meta.get("heldout_fingerprint") != heldout_fingerprint(held):
            raise RuntimeError(f"{plan.id}: teacher {plan.teacher!r} was not dumped on these data.heldout rows; re-run it")
        h = ops.evaluate(model, held, data_cfg, seed, teacher, "heldout")
        metrics.update({f"heldout_{k}": v for k, v in h.items() if k in ("ppl", "kl", "top1_agreement", "tokens")})
    local = Path(model_path)
    metrics["weights_mb"] = round(
        ((ops.dir_bytes(local) if local.is_dir() else 0) + (ops.dir_bytes(adapter) if adapter else 0)) / 1e6, 1
    )
    if cfg.eval_cmd:
        metrics.update(run_eval_cmd(cfg.eval_cmd, model_path, adapter))
    if cfg.suite and cfg.suite.code_nll:
        metrics.update(code_nll(cfg.suite, model, tokenizer, ctx.stage_dir(plan.id) / "code_nll.json"))
    if cfg.suite and cfg.suite.run:
        del model  # free the memory before the server loads its own copy
        mx.clear_cache()
        metrics.update(run_suite(cfg.suite, model_path, adapter, ctx.stage_dir(plan.id) / "eval_report.json", seed))
    baseline = ctx.result(plan.baseline)["metrics"] if plan.baseline else None
    fails = check(cfg, metrics, baseline)
    if cfg.suite:
        if baseline is not None and baseline.get("suite_hash") not in (None, metrics.get("suite_hash")):
            fails.append("baseline gate ran a different suite")
        fails += check_suite(cfg, metrics, baseline)
        metrics["suite_signal"] = has_signal(metrics, baseline)
        if not metrics["suite_signal"] and cfg.suite.run:
            ctx.log(f"[warn] {plan.id}: every suite metric is 0 here and in the baseline; this gate says nothing about the suite")
    result = {"metrics": metrics, "passed": not fails, "failures": fails, "adapter": adapter}
    if cfg.suite and cfg.suite.run:
        result["eval_report"] = str(ctx.stage_dir(plan.id) / "eval_report.json")
    ctx.log(f"[gate] {plan.id}: {'PASS' if not fails else 'FAIL'} {json.dumps(metrics)}")
    if fails and cfg.on_fail == "stop":
        # Keep the measurements in state.json even though the run stops here.
        ctx.state["stages"][plan.id]["result"] = result
        raise GateFailed(f"{plan.id}: " + "; ".join(fails))
    return result

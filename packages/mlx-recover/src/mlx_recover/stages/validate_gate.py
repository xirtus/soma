"""Quality gate: measure the current model (plus adapter) and stop the run if it misses a threshold.

Built-in metrics come from the calibration valid split: perplexity, and KL / top-1 agreement
against the teacher dump. `eval_cmd` plugs in an external verifier such as the shared eval suite.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import mlx.core as mx

from .. import ops
from ..data import fingerprint
from ..runner import GateFailed


def check(cfg, metrics: dict, baseline: dict | None) -> list[str]:
    """Reasons the gate fails (empty list means pass). Pure function, no MLX."""
    fails = []
    if baseline is not None and "ppl" in metrics:
        metrics["ppl_ratio"] = metrics["ppl"] / baseline["ppl"]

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
    return fails


@contextlib.contextmanager
def serve(model_path: str, adapter: str | None, port: int, startup_seconds: int):
    """Serve the model with `mlx_lm.server` and yield its OpenAI-compatible base URL."""
    argv = [sys.executable, "-m", "mlx_lm", "server", "--model", model_path, "--port", str(port)]
    if adapter:
        argv += ["--adapter-path", adapter]
    proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}/v1"
    try:
        deadline = time.time() + startup_seconds
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"mlx_lm.server exited with code {proc.returncode} before it was ready")
            try:
                urllib.request.urlopen(url + "/models", timeout=2).close()
                break
            except OSError:
                if time.time() > deadline:
                    raise RuntimeError(f"mlx_lm.server was not ready after {startup_seconds}s") from None
                time.sleep(1)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


def run_suite(suite, model_path: str, adapter: str | None, out: Path, seed: int) -> dict:
    """Run the suite command against the served model. Returns {'suite/<metric>': value, ...}.

    A non-zero exit or a missing report is an infrastructure error, never a score of zero.
    """
    out.unlink(missing_ok=True)
    with serve(model_path, adapter, suite.port, suite.startup_seconds) as endpoint:
        subs = {"endpoint": endpoint, "model": model_path, "out": str(out), "seed": str(seed)}
        argv = [a.format(**subs) for a in suite.cmd]
        proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"suite command failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
    report = json.loads(out.read_text())
    metrics = {f"suite/{k}": v for k, v in report["metrics"].items()}
    return metrics | {"suite_id": report.get("suite", {}).get("id", ""), "suite_hash": report.get("suite", {}).get("hash", "")}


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
    local = Path(model_path)
    metrics["weights_mb"] = round(
        ((ops.dir_bytes(local) if local.is_dir() else 0) + (ops.dir_bytes(adapter) if adapter else 0)) / 1e6, 1
    )
    if cfg.eval_cmd:
        metrics.update(run_eval_cmd(cfg.eval_cmd, model_path, adapter))
    if cfg.suite:
        del model  # free the memory before the server loads its own copy
        mx.clear_cache()
        metrics.update(run_suite(cfg.suite, model_path, adapter, ctx.stage_dir(plan.id) / "eval_report.json", seed))
    baseline = ctx.result(plan.baseline)["metrics"] if plan.baseline else None
    fails = check(cfg, metrics, baseline)
    if cfg.suite:
        if baseline is not None and baseline.get("suite_hash") not in (None, metrics.get("suite_hash")):
            fails.append("baseline gate ran a different suite")
        fails += check_suite(cfg, metrics, baseline)
    result = {"metrics": metrics, "passed": not fails, "failures": fails, "adapter": adapter}
    ctx.log(f"[gate] {plan.id}: {'PASS' if not fails else 'FAIL'} {json.dumps(metrics)}")
    if fails and cfg.on_fail == "stop":
        # Keep the measurements in state.json even though the run stops here.
        ctx.state["stages"][plan.id]["result"] = result
        raise GateFailed(f"{plan.id}: " + "; ".join(fails))
    return result

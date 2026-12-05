"""Quality gate: measure the current model (plus adapter) and stop the run if it misses a threshold.

Built-in metrics come from the calibration valid split: perplexity, and KL / top-1 agreement
against the teacher dump. `eval_cmd` plugs in an external verifier such as the shared eval suite.
"""

from __future__ import annotations

import json
import subprocess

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

    metrics = ops.evaluate(model, valid, data_cfg, seed, teacher)
    if cfg.eval_cmd:
        metrics.update(run_eval_cmd(cfg.eval_cmd, model_path, adapter))
    baseline = ctx.result(plan.baseline)["metrics"] if plan.baseline else None
    fails = check(cfg, metrics, baseline)
    result = {"metrics": metrics, "passed": not fails, "failures": fails, "adapter": adapter}
    ctx.log(f"[gate] {plan.id}: {'PASS' if not fails else 'FAIL'} {json.dumps(metrics)}")
    if fails and cfg.on_fail == "stop":
        # Keep the measurements in state.json even though the run stops here.
        ctx.state["stages"][plan.id]["result"] = result
        raise GateFailed(f"{plan.id}: " + "; ".join(fails))
    return result

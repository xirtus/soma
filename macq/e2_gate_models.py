# SPDX-License-Identifier: Apache-2.0
"""Run the Fnords small-model suite gate on models that already exist (no re-compression).

    python macq/e2_gate_models.py --teacher HF_ID_OR_DIR --cand NAME=MODEL_DIR[,ADAPTER_DIR] ... --out DIR

Same checks as a `validate_gate` stage with
  suite: {evals: smoke, max_tokens: 4096, code_nll: true, max_code_nll_ratio: 1.10, max_regression: 0.05}
against the teacher as baseline: pass rate may not fall, build_rate may drop by at most 0.05,
code_nll at most 1.10x the teacher's. Writes DIR/<name>.eval_report.json and DIR/gate.json.
"""
import argparse, gc, json, sys
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download

from mlx_recover import ops
from mlx_recover.recipe import ValidateGate
from mlx_recover.stages import validate_gate as vg

SUITE = {"evals": "smoke", "max_tokens": 4096, "code_nll": True, "max_code_nll_ratio": 1.10,
         "min_delta": 0.0, "max_regression": 0.05}


def measure(gate, name, model, adapter, out):
    m, tok, _ = ops.load_model(model, adapter_path=adapter)
    metrics = vg.code_nll(gate.suite, m, tok)
    del m
    gc.collect(); mx.clear_cache()
    metrics |= vg.run_suite(gate.suite, model, adapter, out / f"{name}.eval_report.json", seed=123)
    print(name, json.dumps(metrics), file=sys.stderr, flush=True)
    return metrics


def cached_snapshot(repo):
    """The cached snapshot dir of `repo`. Newer huggingface_hub rejects offline snapshots that
    lack README/LICENSE/.gitattributes, which jobs that fetched only model files never have."""
    from huggingface_hub import constants
    root = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    ref = root / "refs" / "main"
    snaps = [root / "snapshots" / ref.read_text().strip()] if ref.is_file() else []
    snaps += sorted((root / "snapshots").glob("*"), key=lambda d: d.stat().st_mtime, reverse=True)
    for d in snaps:
        if (d / "config.json").is_file():
            return str(d)
    return snapshot_download(repo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--cand", action="append", default=[])
    ap.add_argument("--workdir", help="a fnords workdir whose state.json resolves --stage candidates")
    ap.add_argument("--stage", action="append", default=[],
                    help="NAME=LORA_STAGE_ID: the model and adapter that stage's result names (a discarded adapter means model only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.stage:
        wd = Path(a.workdir)
        stages = json.loads((wd / "state.json").read_text())["stages"]

        def local(p):  # state.json paths may be relative to wherever fnords ran
            if not p:
                return ""
            q = Path(p)
            return str(q) if q.is_absolute() and q.exists() else str(wd / "stages" / q.as_posix().split("/stages/", 1)[-1])

        for spec in a.stage:
            name, sid = spec.split("=", 1)
            lora = stages[sid]
            model = stages[lora["model"]]["result"]["model"]  # DWQ may have passed its input through
            a.cand.append(f"{name}={local(model)}," + local((lora.get("result") or {}).get("adapter")))
    teacher = a.teacher if Path(a.teacher).is_dir() else cached_snapshot(a.teacher)
    base_gate = ValidateGate(stage="validate_gate", suite=dict(SUITE, max_code_nll_ratio=None, min_score=0.0))
    gate = ValidateGate(stage="validate_gate", suite=SUITE)
    res = {"suite": SUITE, "teacher": {"model": a.teacher, "metrics": measure(base_gate, "teacher", teacher, None, out)}}
    base = res["teacher"]["metrics"]
    for c in a.cand:
        name, paths = c.split("=", 1)
        model, _, adapter = paths.partition(",")
        if not Path(model).is_dir():
            res[name] = {"error": f"{model} not found"}
            continue
        mets = measure(gate, name, model, adapter or None, out)
        fails = vg.check_suite(gate, mets, base)
        res[name] = {"model": model, "adapter": adapter or None, "metrics": mets, "passed": not fails, "failures": fails}
        (out / "gate.json").write_text(json.dumps(res, indent=1))
    (out / "gate.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict) and "passed" in v:
            print(f"{k}: {'PASS' if v['passed'] else 'FAIL'} {v['failures']}")


if __name__ == "__main__":
    main()

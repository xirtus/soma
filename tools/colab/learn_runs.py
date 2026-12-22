# SPDX-License-Identifier: GPL-3.0-or-later
"""`soma learn` on a GPU machine: every model as its own teacher, several seeds, one summary.

    python learn_runs.py --out /content/out [--models ID,ID] [--seeds 0,1,2] [--doc FILE]

Needs torch, transformers, peft, soma-contract and soma-harness. Everything but the adapters is copied to --out;
`summary.json` is rewritten after every run, so a machine that dies keeps what it finished."""
import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODELS = "Qwen/Qwen3-0.6B,Qwen/Qwen3-1.7B,unsloth/Llama-3.2-3B-Instruct"
KEEP = ["report.json", "report-baseline.json", "report-candidate.json", "transcript-baseline.jsonl",
        "transcript-candidate.jsonl", "facts.jsonl", "heldout.jsonl", "train.log"]
TOML = '''base_path = "{base}"
seed = {seed}

[serve]
command = "{py} {here}/torch_serve.py --model {{base}} --port {{port}}"

[train]
command = "{py} {here}/torch_train.py -c {{lora_config}} --model {{base}} --data {{data}} --adapter-path {{out}} --iters {{iters}} --batch-size {{batch_size}} --num-layers {{num_layers}} --learning-rate {{learning_rate}} --max-seq-length {{max_seq_length}} --seed {seed}"
'''


def soma(*args: str, log: Path | None = None) -> int:
    argv = [sys.executable, "-m", "soma.cli", *args]
    p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log:
        log.write_text(p.stdout)
    if p.returncode not in (0, 3):  # 3: the gate discarded the craft, which is a result
        print(p.stdout[-3000:], flush=True)
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("/tmp/learn-runs"))
    ap.add_argument("--models", default=MODELS)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--doc", type=Path, default=REPO / "packages/soma-harness/examples/learn/tarn-ridge.md")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.work.mkdir(parents=True, exist_ok=True)
    import peft
    import transformers
    summary = {"backend": "pytorch", "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
               "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"cpu {platform.machine()}",
               "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               "doc": a.doc.name, "runs": []}
    failed = False
    for model in a.models.split(","):
        tag = model.split("/")[-1].lower()
        base = a.work / "models" / tag
        snapshot_download(model, local_dir=base, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
        shutil.rmtree(base / ".cache", ignore_errors=True)  # not part of the model the bundle hashes
        for seed in (int(s) for s in a.seeds.split(",")):
            print(f"== {model} seed {seed}", flush=True)
            out, bundle = a.out / f"{tag}-s{seed}", a.work / f"{tag}-s{seed}.soma"
            out.mkdir(exist_ok=True)
            shutil.rmtree(bundle, ignore_errors=True)
            row, t0 = {"model": model, "seed": seed}, time.time()
            rc = soma("init", str(bundle), "--name", tag, "--base-id", model, "--base-path", str(base), log=out / "init.log")
            if rc == 0:
                (bundle / "learn.toml").write_text(TOML.format(base=base, seed=seed, py=sys.executable, here=HERE))
                rc = soma("learn", str(a.doc), "-C", str(bundle), log=out / "run.log")
            row.update(exit=rc, seconds=round(time.time() - t0, 1))
            for run in sorted((bundle / "learn" / "runs").glob("*"))[-1:]:
                for f in KEEP:
                    if (run / f).is_file():
                        shutil.copy(run / f, out / f)
                for log in run.glob("server*.log"):
                    (out / log.name).write_text(log.read_text()[-20000:])
                if (run / "report.json").is_file():
                    row["report"] = json.loads((run / "report.json").read_text())
            failed |= rc not in (0, 3)
            summary["runs"].append(row)
            (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            shutil.rmtree(bundle, ignore_errors=True)
            print(f"== {model} seed {seed}: exit {rc}, {row['seconds']} s", flush=True)
        shutil.rmtree(base, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

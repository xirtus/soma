# SPDX-License-Identifier: GPL-3.0-or-later
"""A stand-in for soma/trainers/mlx_grpo.py: same spec, same metrics lines, same checkpoint files, real reward command.

Its "policy" is a number p that starts at 0 and moves toward what the reward prefers: an answer is the task's
last word when a coin with bias p says so, else junk. It "learns" by raising p when the rewarded answers were
the good ones, so the test exercises the whole loop including the reward command.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

spec = json.loads(Path(sys.argv[1]).read_text())
out = Path(spec["out"])
out.mkdir(parents=True, exist_ok=True)
tasks = [json.loads(x) for x in Path(spec["tasks"]).read_text().splitlines()]
val = [json.loads(x) for x in Path(spec["val_tasks"]).read_text().splitlines()]
rng, p = random.Random(spec["seed"]), 0.25


def emit(rec):
    with open(spec["metrics"], "a") as f:
        f.write(json.dumps(rec) + "\n")


def score(tag, rolls):
    rin, rout = out / f"r-{tag}.jsonl", out / f"w-{tag}.jsonl"
    rin.write_text("".join(json.dumps(r) + "\n" for r in rolls))
    argv = [a.replace("{rollouts}", str(rin)).replace("{rewards}", str(rout)) for a in spec["reward_cmd"]]
    subprocess.run(argv, check=True)
    got = {r["id"]: r["reward"] for r in map(json.loads, rout.read_text().splitlines())}
    rin.unlink(), rout.unlink()
    return got


def answer(task, good):
    return task["messages"][-1]["content"].split()[-1] if good else "this is a long and wrong answer to the question asked"


def evaluate(step):
    got = score(f"val{step}", [{"id": t["id"], "task": t["id"], "completion": answer(t, p > 0.5)} for t in val])
    mean = sum(got.values()) / len(got)
    emit({"kind": "val", "step": step, "val_reward": mean, "val_loss": 1 - mean, "solved": sum(v >= 1 for v in got.values()), "tasks": len(got)})


emit({"kind": "data", "tasks": len(tasks), "val_tasks": len(val), "iters": spec["steps"]})
(out / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora", "num_layers": spec["num_layers"], "lora_parameters": {
    "keys": spec["lora_keys"], "rank": spec["lora_rank"], "scale": spec["lora_scale"], "dropout": spec["lora_dropout"]}}))
evaluate(0)
for step in range(1, spec["steps"] + 1):
    rolls, good = [], {}
    for g in range(spec["prompts_per_step"]):
        t = tasks[(step * 7 + g) % len(tasks)]
        for j in range(spec["group_size"]):
            rid = f"s{step}-g{g}-{j}"
            good[rid] = rng.random() < p
            rolls.append({"id": rid, "task": t["id"], "completion": answer(t, good[rid])})
    got = score(f"s{step}", rolls)
    mean = sum(got.values()) / len(got)
    lift = sum((got[i] - mean) * (1 if good[i] else -1) for i in got)  # do the rewarded answers tend to be the good ones?
    p = min(1.0, p + 0.2) if lift > 0 else p
    emit({"kind": "train", "step": step, "mean_reward": mean, "groups": spec["prompts_per_step"],
          "groups_with_signal": spec["prompts_per_step"] if lift else 0, "train_loss": None})
    if step % spec["checkpoint_steps"] == 0 or step == spec["steps"]:
        for name in ("adapters.safetensors", f"{step:07d}_adapters.safetensors"):
            (out / name).write_text(json.dumps({"step": step, "p": p}))
        evaluate(step)
emit({"kind": "done"})

# SPDX-License-Identifier: GPL-3.0-or-later
"""Reward-based LoRA training on MLX: the model tries, a verifier scores, the good tries are reinforced.

    python mlx_grpo.py SPEC.json

One process holds the model for the whole run, so a 16 GB machine never loads it twice. Each step:

  1. pick `prompts_per_step` tasks and sample `group_size` answers to each from the current weights;
  2. hand all answers to the reward command (a compiler and hidden tests, or anything else that can
     score an answer) and read one number per answer back;
  3. within each task's group, an answer's advantage is its reward minus the group's mean (divided by
     the group's spread when `normalize_advantage` is on). A group whose answers all scored the same
     teaches nothing and is skipped;
  4. one gradient step on  sum_i  advantage_i * mean_token_NLL(answer_i | task): answers that beat
     their group become more likely, answers below it less likely. Gradients are accumulated one
     answer at a time, so memory is that of a single sequence.

This is the group-relative policy gradient of GRPO with one update per batch of fresh samples, which
needs no clipping or importance ratios. There is no value model and no reward model.

Every `checkpoint_steps` steps it writes `NNNNNNN_adapters.safetensors` and answers the validation
tasks greedily; the mean reward of those answers is the checkpoint's score.

Contract with the caller (soma.tune): SPEC.json as written by Tune.trainer_spec; JSON lines appended to
spec["metrics"]:
    {"kind": "data", ...}
    {"kind": "train", "step": N, "mean_reward": x, "groups": g, "groups_with_signal": k, ...}
    {"kind": "val", "step": N, "val_reward": x, "val_loss": 1 - x}
The reward command is spec["reward_cmd"] (a list; "{rollouts}" and "{rewards}" are replaced by paths).
It reads JSON lines {"id", "task", "completion"} and must write JSON lines {"id", "reward"} with every id.
This file imports nothing from soma.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path


def emit(path: str, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text("utf-8").splitlines() if line.strip()]


def score(spec: dict, work: Path, tag: str, rollouts: list[dict]) -> dict:
    """Run the reward command on a batch of answers. Returns id -> reward."""
    rin, rout = work / f"rollouts-{tag}.jsonl", work / f"rewards-{tag}.jsonl"
    rin.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rollouts), "utf-8")
    rout.unlink(missing_ok=True)
    argv = [a.replace("{rollouts}", str(rin)).replace("{rewards}", str(rout)) for a in spec["reward_cmd"]]
    p = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=float(spec.get("reward_timeout_s", 3600)))
    if p.returncode != 0 or not rout.is_file():
        raise SystemExit(f"the reward command failed (exit {p.returncode}): {p.stdout.decode('utf-8', 'replace')[-600:]}")
    got = {r["id"]: float(r["reward"]) for r in read_jsonl(rout)}
    missing = [r["id"] for r in rollouts if r["id"] not in got]
    if missing:
        raise SystemExit(f"the reward command returned no reward for {len(missing)} answers (first: {missing[0]})")
    if not spec.get("keep_rollouts", False):
        rin.unlink(missing_ok=True)
        rout.unlink(missing_ok=True)
    return got


def advantages(rewards: list[float], normalize: bool) -> list[float] | None:
    """Reward minus the group mean, optionally in units of the group's spread. None when nothing differs."""
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    if var < 1e-12:
        return None
    std = var ** 0.5
    return [(r - mean) / (std + 1e-4) if normalize else (r - mean) for r in rewards]


def main(argv: list[str]) -> int:
    spec = json.loads(Path(argv[1]).read_text("utf-8"))
    metrics, out = spec["metrics"], Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    work = out.parent / "rollouts"
    work.mkdir(exist_ok=True)

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import load

    seed = int(spec["seed"])
    rng = random.Random(seed)
    mx.random.seed(seed)
    model, tok = load(spec["model"])
    tasks, val_tasks = read_jsonl(spec["tasks"]), read_jsonl(spec["val_tasks"])
    if not tasks:
        raise SystemExit("no training tasks")
    num_layers = min(int(spec["num_layers"]), len(model.layers)) if int(spec["num_layers"]) > 0 else len(model.layers)
    lora = {"keys": list(spec["lora_keys"]), "rank": int(spec["lora_rank"]), "scale": float(spec["lora_scale"]),
            "dropout": float(spec["lora_dropout"])}
    model.freeze()
    linear_to_lora_layers(model, num_layers, lora)
    if spec.get("resume_adapter_file"):
        model.load_weights(spec["resume_adapter_file"], strict=False)
    (out / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "num_layers": num_layers, "lora_parameters": lora, "model": spec["model"],
        "method": "grpo", "seed": seed}, indent=1))
    opt = optim.Adam(learning_rate=float(spec["learning_rate"]))
    G, P = int(spec["group_size"]), min(int(spec["prompts_per_step"]), len(tasks))
    steps, k = int(spec["steps"]), int(spec["checkpoint_steps"])
    max_new, limit = int(spec["max_new_tokens"]), int(spec["max_seq_length"])
    sampler = make_sampler(temp=float(spec["temperature"]))
    greedy = make_sampler(temp=0.0)
    emit(metrics, {"kind": "data", "tasks": len(tasks), "val_tasks": len(val_tasks), "iters": steps, "num_layers": num_layers,
                   "model_layers": len(model.layers), "group_size": G, "prompts_per_step": P})

    def prompt_ids(task) -> list[int]:
        # Thinking off unless the spec asks: a small model that thinks spends its whole answer budget on it.
        ids = tok.apply_chat_template(task["messages"], add_generation_prompt=True,
                                      enable_thinking=bool(spec.get("think", False)))
        return list(ids)

    def answer(ids: list[int], smp) -> tuple[list[int], str]:
        """Sample one answer. Returns its token ids (end-of-sequence included when the model stopped) and text."""
        toks, text = [], ""
        for r in stream_generate(model, tok, ids, max_tokens=max_new, sampler=smp):
            toks.append(int(r.token))
            text += r.text
        return toks, text

    def nll(m, seq, n_prompt):
        x = mx.array(seq[:-1])[None]
        logits = m(x)[0].astype(mx.float32)
        targets = mx.array(seq[1:])
        ce = nn.losses.cross_entropy(logits, targets, reduction="none")
        return ce[n_prompt - 1:].mean()  # answer positions only

    grad_fn = nn.value_and_grad(model, nll)

    def evaluate(step: int) -> None:
        if not val_tasks:
            return
        model.eval()
        rolls = []
        for t in val_tasks:
            _, text = answer(prompt_ids(t), greedy)
            rolls.append({"id": t["id"], "task": t["id"], "completion": text})
        got = score(spec, work, f"val-{step}", rolls)
        mean = sum(got.values()) / len(got)
        emit(metrics, {"kind": "val", "step": step, "val_reward": mean, "val_loss": 1.0 - mean,
                       "solved": sum(1 for v in got.values() if v >= 1.0), "tasks": len(got)})

    def save(step: int) -> None:
        weights = dict(tree_flatten(model.trainable_parameters()))
        for name in ("adapters.safetensors", f"{step:07d}_adapters.safetensors"):
            mx.save_safetensors(str(out / name), weights)

    evaluate(0)  # the bare base (or the adapter resumed from): the number every checkpoint is compared with
    order: list[int] = []
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        model.eval()
        batch = []
        for _ in range(P):
            if not order:
                order = list(range(len(tasks)))
                rng.shuffle(order)
            batch.append(tasks[order.pop()])
        groups, rolls = [], []
        for gi, t in enumerate(batch):
            ids = prompt_ids(t)
            members = []
            for j in range(G):
                toks, text = answer(ids, sampler)
                rid = f"s{step}-g{gi}-{j}"
                members.append({"id": rid, "tokens": toks})
                rolls.append({"id": rid, "task": t["id"], "completion": text})
            groups.append((ids, members))
        sample_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        got = score(spec, work, f"step-{step}", rolls)
        reward_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        model.train()
        total, used, signal, loss_sum, skipped_long = None, 0, 0, 0.0, 0
        for ids, members in groups:
            adv = advantages([got[m["id"]] for m in members], bool(spec["normalize_advantage"]))
            if adv is None:
                continue
            signal += 1
            for m, a in zip(members, adv):
                if abs(a) < 1e-9 or not m["tokens"]:
                    continue
                seq = ids + m["tokens"]
                if len(seq) > limit:
                    skipped_long += 1
                    continue
                value, grads = grad_fn(model, seq, len(ids))
                grads = tree_map(lambda g, a=a: g * a, grads)
                total = grads if total is None else tree_map(lambda x, y: x + y, total, grads)
                mx.eval(total, value)
                loss_sum += a * float(value.item())
                used += 1
        if used:
            total = tree_map(lambda g: g / used, total)
            opt.update(model, total)
            mx.eval(model.parameters(), opt.state)
        rewards = list(got.values())
        emit(metrics, {"kind": "train", "step": step, "mean_reward": sum(rewards) / len(rewards), "max_reward": max(rewards),
                       "solved": sum(1 for r in rewards if r >= 1.0), "answers": len(rewards), "groups": len(groups),
                       "groups_with_signal": signal, "answers_used": used, "too_long": skipped_long,
                       "train_loss": loss_sum / used if used else None, "updated": bool(used),
                       "sample_s": round(sample_s, 2), "reward_s": round(reward_s, 2),
                       "update_s": round(time.perf_counter() - t2, 2), "peak_memory_gb": mx.get_peak_memory() / 1e9})
        if step % k == 0 or step == steps:
            save(step)
            evaluate(step)
    emit(metrics, {"kind": "done", "peak_memory_gb": mx.get_peak_memory() / 1e9})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

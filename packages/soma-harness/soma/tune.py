# SPDX-License-Identifier: GPL-3.0-or-later
"""`soma tune`: fine-tuning jobs on your own machine, ending in a craft.

A job takes a chat dataset (one {"messages": [...]} object per line), trains a LoRA on the bundle's frozen
base, scores a checkpoint on held-out rows at a fixed interval, and packages the checkpoint with the lowest
validation loss as a `soma.craft/0.2` pinned to the base hash. Every setting has an `auto` value.

    files        uploaded datasets, checked row by row before any model is loaded
    job          queued -> running -> succeeded | failed | cancelled, one at a time
    checkpoints  every `checkpoint_steps` steps, each with its validation loss
    stop early   after `early_stopping_patience` evaluations without a new best
    result       the best checkpoint as a craft, with hashes of its data and recipe

A finished job is a candidate, not a promotion: the craft has no receipt. `soma promote` (or the nightly
gate) decides whether it goes live. Validation loss picks a checkpoint; only a verifier says it is better.

Everything lives in `<bundle>/tune/`. Nothing in the live bundle changes.
"""
from __future__ import annotations

import json
import math
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import uuid
from pathlib import Path

import tomli_w

import soma_contract as sc

from . import __version__ as _VERSION
from .bundle import Bundle
from .util import append_jsonl, atomic_write, file_lock, now, read_jsonl

STANDARD_LORA_KEYS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                      "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
ROLES = ("system", "user", "assistant", "tool")
SCHEDULERS = ("cosine", "linear", "constant", "constant_with_warmup")
OVERLONG = ("error", "drop", "truncate")
VARIANTS = ("lora", "rslora")
FINAL = ("succeeded", "failed", "cancelled")
TRAINER = Path(__file__).parent / "trainers" / "mlx_lora.py"

DEFAULT_TOML = '''# soma tune: local fine-tuning jobs. Paths may use ~.
base_path = "{base_path}"     # weights of the bundle's base model, as the trainer loads them
license = "Apache-2.0"        # licence written into the crafts
keep_checkpoints = "all"      # "best": delete the other checkpoints when a job ends (small disks)

[train]
python = "{python}"           # the Python that has the trainer's packages (mlx-lm for the default trainer)
# {{python}} {{trainer}} {{spec}} are filled in. Any program that follows the contract in
# soma/trainers/mlx_lora.py can stand here.
command = "{{python}} {{trainer}} {{spec}}"
timeout_s = 21600
# A craft may only adapt these seven projections (CONTRACT.md v0.2, rule lora-targets).
lora_keys = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
'''


class TuneError(RuntimeError):
    pass


# ---------------------------------------------------------------- settings

def _pos_int(v):
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError("must be a whole number of 1 or more")
    return v


def _num(lo, hi, *, lo_open=False):
    def check(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("must be a number")
        if v > hi or v < lo or (lo_open and v == lo):
            raise ValueError(f"must be {'above' if lo_open else 'at least'} {lo} and at most {hi}")
        return float(v)
    return check


def _choice(options):
    def check(v):
        if v not in options:
            raise ValueError(f"must be one of {', '.join(options)}")
        return v
    return check


def _patience(v):
    return None if v is None else _pos_int(v)


# name -> (check, value used for "auto"; None means "worked out from the data")
SETTINGS = {
    "n_epochs": (_num(0, 1000, lo_open=True), 3.0),
    "batch_size": (_pos_int, None),
    "learning_rate": (_num(0, 1, lo_open=True), 1e-4),
    "learning_rate_multiplier": (_num(0, 1000, lo_open=True), 1.0),
    "lr_scheduler": (_choice(SCHEDULERS), "cosine"),
    "warmup_ratio": (_num(0, 0.9), 0.05),
    "weight_decay": (_num(0, 1), 0.0),
    "checkpoint_steps": (_pos_int, None),
    "eval_steps_per_epoch": (_pos_int, 4),
    "early_stopping_patience": (_patience, None),
    "overlong_row_behavior": (_choice(OVERLONG), "drop"),
    "lora_rank": (_pos_int, 8),
    "lora_alpha": (_num(0, 1e6, lo_open=True), None),
    "lora_dropout": (_num(0, 0.9), 0.0),
    "lora_variant": (_choice(VARIANTS), "lora"),
    "num_layers": (lambda v: v if v == -1 else _pos_int(v), 8),
    "max_seq_length": (_pos_int, 2048),
    "max_steps": (_pos_int, 1000),
    "seed": (lambda v: _pos_int(v + 1) - 1, 0),
}
# Settings of a reward job (method "reward"): the model tries, a reward command scores, good tries are reinforced.
REWARD_SETTINGS = {
    "steps": (_pos_int, 30),
    "prompts_per_step": (_pos_int, 4),
    "group_size": (lambda v: _pos_int(v - 1) + 1, 4),
    "max_new_tokens": (_pos_int, 512),
    "temperature": (_num(0, 5, lo_open=True), 1.0),
    "learning_rate": (_num(0, 1, lo_open=True), 5e-5),
    "normalize_advantage": (lambda v: _choice((True, False))(v), True),
    "checkpoint_steps": (_pos_int, 5),
    "early_stopping_patience": (_patience, None),
    "lora_rank": (_pos_int, 8),
    "lora_alpha": (_num(0, 1e6, lo_open=True), None),
    "lora_dropout": (_num(0, 0.9), 0.0),
    "lora_variant": (_choice(VARIANTS), "lora"),
    "num_layers": (lambda v: v if v == -1 else _pos_int(v), 8),
    "max_seq_length": (_pos_int, 2048),
    "seed": (lambda v: _pos_int(v + 1) - 1, 0),
}
GRPO_TRAINER = Path(__file__).parent / "trainers" / "mlx_grpo.py"
AUTO_SCALE = 20.0  # mlx-lm's default s in y = Wx + s*B(Ax); alpha is derived from it when left on auto


def ram_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def resolve_settings(requested: dict | None, n_train: int, *, ram: float | None = None) -> tuple[dict, list[str]]:
    """Every setting with a concrete value, plus the names that were left on auto.

    `requested` maps names to values; a missing name, "auto" or (except for early_stopping_patience) None
    means auto. Raises TuneError naming every bad setting at once."""
    requested = dict(requested or {})
    if requested.pop("top_k_gating", "auto") not in ("auto", None):
        raise TuneError("top_k_gating is not supported: crafts adapt the seven attention and MLP projections only")
    unknown = sorted(set(requested) - set(SETTINGS))
    if unknown:
        raise TuneError(f"unknown settings: {', '.join(unknown)}. Known: {', '.join(SETTINGS)}")
    out, auto, bad = {}, [], []
    for name, (check, default) in SETTINGS.items():
        v = requested.get(name, "auto")
        if v == "auto" or (v is None and name != "early_stopping_patience"):
            auto.append(name)
            out[name] = default
            continue
        try:
            out[name] = check(v)
        except (ValueError, TypeError) as e:
            bad.append(f"{name} {e} (got {v!r})")
    if bad:
        raise TuneError("; ".join(bad))
    if n_train < 1:
        raise TuneError("the training set is empty")
    if out["batch_size"] is None:
        ram = ram_gb() if ram is None else ram
        out["batch_size"] = min(n_train, 1 if ram is None or ram <= 24 else 4)
    if out["batch_size"] > n_train:
        raise TuneError(f"batch_size {out['batch_size']} is larger than the {n_train} training rows")
    if out["lora_alpha"] is None:  # the same strength s for either variant
        r = out["lora_rank"]
        out["lora_alpha"] = AUTO_SCALE * (math.sqrt(r) if out["lora_variant"] == "rslora" else r)
    per_epoch = math.ceil(n_train / out["batch_size"])
    out["steps"] = max(1, min(out["max_steps"], math.ceil(out["n_epochs"] * n_train / out["batch_size"])))
    if out["checkpoint_steps"] is None:
        out["checkpoint_steps"] = max(1, per_epoch // out["eval_steps_per_epoch"])
    out["checkpoint_steps"] = min(out["checkpoint_steps"], out["steps"])
    out["steps_per_epoch"] = per_epoch
    return out, auto


def resolve_reward_settings(requested: dict | None, n_tasks: int) -> tuple[dict, list[str]]:
    """Reward-job settings with concrete values, plus the names left on auto."""
    requested = dict(requested or {})
    unknown = sorted(set(requested) - set(REWARD_SETTINGS))
    if unknown:
        raise TuneError(f"unknown settings: {', '.join(unknown)}. Known: {', '.join(REWARD_SETTINGS)}")
    out, auto, bad = {}, [], []
    for name, (check, default) in REWARD_SETTINGS.items():
        v = requested.get(name, "auto")
        if v == "auto" or (v is None and name != "early_stopping_patience"):
            auto.append(name)
            out[name] = default
            continue
        try:
            out[name] = check(v)
        except (ValueError, TypeError) as e:
            bad.append(f"{name} {e} (got {v!r})")
    if bad:
        raise TuneError("; ".join(bad))
    if n_tasks < 1:
        raise TuneError("a reward job needs at least one task")
    if out["lora_alpha"] is None:
        r = out["lora_rank"]
        out["lora_alpha"] = AUTO_SCALE * (math.sqrt(r) if out["lora_variant"] == "rslora" else r)
    out["prompts_per_step"] = min(out["prompts_per_step"], n_tasks)
    out["checkpoint_steps"] = min(out["checkpoint_steps"], out["steps"])
    return out, auto


def check_tasks(text: str, *, name: str = "tasks") -> list[dict]:
    """Tasks of a reward job: one {"id", "messages"} per line, ending on the user's turn (the model answers)."""
    rows, seen = [], set()
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise TuneError(f"{name}: row {n}: not JSON ({e.msg})") from e
        msgs = row.get("messages") if isinstance(row, dict) else None
        if (not isinstance(msgs, list) or not msgs or any(not isinstance(m, dict) or m.get("role") not in ROLES
                                                           or not isinstance(m.get("content"), str) for m in msgs)):
            raise TuneError(f'{name}: row {n}: needs a "messages" list of role and content')
        if msgs[-1]["role"] != "user":
            raise TuneError(f"{name}: row {n}: the last message must be the user's; the model writes the answer")
        tid = str(row.get("id", f"task{n}"))
        if tid in seen:
            raise TuneError(f"{name}: row {n}: id {tid!r} is used twice")
        seen.add(tid)
        rows.append({"id": tid, "messages": msgs})
    if not rows:
        raise TuneError(f"{name}: no tasks")
    return rows


def lora_scale(s: dict) -> float:
    """s in y = Wx + s*B(Ax), which is what mlx-lm calls scale."""
    r = s["lora_rank"]
    return s["lora_alpha"] / (math.sqrt(r) if s["lora_variant"] == "rslora" else r)


# ---------------------------------------------------------------- datasets

def check_rows(text: str, *, name: str = "file", max_errors: int = 5) -> tuple[list[dict], dict]:
    """Parse a chat dataset and check each row. Returns the rows and counts; raises TuneError with row numbers."""
    rows, errors, chars = [], [], 0
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        why = None
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            row, why = None, f"not JSON ({e.msg})"
        if why is None:
            msgs = row.get("messages") if isinstance(row, dict) else None
            if not isinstance(msgs, list) or not msgs:
                why = 'needs a non-empty "messages" list'
            else:
                for m in msgs:
                    if not isinstance(m, dict) or m.get("role") not in ROLES:
                        why = f"every message needs a role in {', '.join(ROLES)}"
                    elif not isinstance(m.get("content"), str) and not (m["role"] == "assistant" and m.get("tool_calls")):
                        why = "every message needs text content"
                    if why:
                        break
                if why is None and msgs[-1]["role"] != "assistant":
                    why = "the last message must be the assistant's answer (the part that is learned)"
                if why is None and not any(m["role"] == "user" for m in msgs):
                    why = "needs a user message"
        if why:
            errors.append(f"row {n}: {why}")
            continue
        keep = {"messages": msgs}
        if isinstance(row.get("tools"), list):
            keep["tools"] = row["tools"]
        rows.append(keep)
        chars += sum(len(m.get("content") or "") for m in msgs)
    if errors:
        more = f" (and {len(errors) - max_errors} more)" if len(errors) > max_errors else ""
        raise TuneError(f"{name}: " + "; ".join(errors[:max_errors]) + more)
    if not rows:
        raise TuneError(f"{name}: no rows")
    return rows, {"rows": len(rows), "chars": chars, "approx_tokens": chars // 4}


def split_rows(rows: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Hold out a tenth of the rows (at least one) for validation, the same ones for the same seed."""
    if len(rows) < 2:
        raise TuneError("a job needs at least 2 rows: one to train on and one held out for validation")
    idx = list(range(len(rows)))
    random.Random(f"soma-tune:{seed}").shuffle(idx)
    held = set(idx[:max(1, round(len(rows) / 10))])
    return [r for i, r in enumerate(rows) if i not in held], [r for i, r in enumerate(rows) if i in held]


# ---------------------------------------------------------------- config

class TuneConfig:
    def __init__(self, *, base_path: str, license: str = "Apache-2.0", keep_checkpoints: str = "all", train: dict | None = None):
        t = {"python": sys.executable, "command": "{python} {trainer} {spec}", "timeout_s": 6 * 3600,
             "reward_command": "{python} {trainer} {spec}",
             "lora_keys": list(STANDARD_LORA_KEYS), "poll_s": 0.5, **(train or {})}
        if keep_checkpoints not in ("all", "best"):
            raise TuneError('keep_checkpoints must be "all" or "best"')
        from soma_contract.rules import LORA_TARGETS
        bad = [k for k in t["lora_keys"] if k.rsplit(".", 1)[-1] not in LORA_TARGETS]
        if bad or not t["lora_keys"]:
            raise TuneError(f"[train].lora_keys may only name {', '.join(LORA_TARGETS)} (CONTRACT.md v0.2 F); got {bad}")
        self.base_path = str(Path(base_path).expanduser())
        self.license, self.keep_checkpoints, self.train = license, keep_checkpoints, t

    @classmethod
    def load(cls, bundle_root: Path) -> "TuneConfig":
        p = Path(bundle_root) / "tune.toml"
        if p.is_file():
            raw = tomllib.loads(p.read_text("utf-8"))
            bad = set(raw) - {"base_path", "license", "keep_checkpoints", "train"}
            if bad:
                raise TuneError(f"tune.toml: unknown keys {sorted(bad)}")
            if not raw.get("base_path"):
                raise TuneError("tune.toml: base_path is required")
            return cls(**raw)
        s = Path(bundle_root) / "sleep.toml"  # the nightly loop already knows where the base is
        if s.is_file():
            base = tomllib.loads(s.read_text("utf-8")).get("base_path")
            if base:
                return cls(base_path=base)
        raise TuneError(f"{p} not found: run `soma tune init --base-path DIR` first")


def write_default_config(bundle_root: str | Path, *, base_path: str, python: str | None = None) -> Path:
    p = Path(bundle_root) / "tune.toml"
    if p.exists():
        raise TuneError(f"{p} already exists")
    p.write_text(DEFAULT_TOML.format(base_path=base_path, python=python or sys.executable))
    return p


# ---------------------------------------------------------------- the service

class Tune:
    def __init__(self, bundle: Bundle | str | Path, cfg: TuneConfig | None = None):
        self.bundle = bundle if isinstance(bundle, Bundle) else Bundle(bundle)
        self.root = self.bundle.root / "tune"
        (self.root / "files").mkdir(parents=True, exist_ok=True)
        (self.root / "jobs").mkdir(exist_ok=True)
        self._cfg = cfg

    @property
    def cfg(self) -> TuneConfig:
        if self._cfg is None:
            self._cfg = TuneConfig.load(self.bundle.root)
        return self._cfg

    def base(self) -> dict:
        return self.bundle.active()["spine"]

    # ---- files

    def add_file(self, data: bytes | str | Path, *, filename: str = "", purpose: str = "fine-tune") -> dict:
        if isinstance(data, Path):
            filename, data = filename or data.name, data.read_bytes()
        raw = data.encode("utf-8") if isinstance(data, str) else data
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise TuneError("the file is not UTF-8 text; give one JSON object per line") from e
        _, stats = check_rows(text, name=filename or "file")
        fid = "file-" + uuid.uuid4().hex[:16]
        meta = {"id": fid, "object": "file", "bytes": len(raw), "created_at": int(time.time()),
                "filename": filename or f"{fid}.jsonl", "purpose": purpose, "hash": sc.hash_bytes(raw), **stats}
        atomic_write(self.root / "files" / f"{fid}.jsonl", raw)
        atomic_write(self.root / "files" / f"{fid}.json", json.dumps(meta) + "\n")
        return meta

    def _id(self, value: str, prefix: str) -> str:
        if not isinstance(value, str) or not value.startswith(prefix) or not value[len(prefix):].isalnum():
            raise TuneError(f"no such {prefix.rstrip('-')}: {value!r}")
        return value

    def file(self, fid: str) -> dict:
        p = self.root / "files" / f"{self._id(fid, 'file-')}.json"
        if not p.is_file():
            raise TuneError(f"no such file: {fid}")
        return json.loads(p.read_text())

    def file_path(self, fid: str) -> Path:
        self.file(fid)
        return self.root / "files" / f"{fid}.jsonl"

    def files(self) -> list[dict]:
        metas = [json.loads(p.read_text()) for p in (self.root / "files").glob("file-*.json")]
        return sorted(metas, key=lambda m: (m["created_at"], m["id"]))

    def delete_file(self, fid: str) -> None:
        self.file(fid)
        for ext in ("json", "jsonl"):
            (self.root / "files" / f"{fid}.{ext}").unlink(missing_ok=True)

    # ---- jobs

    def _dir(self, jid: str) -> Path:
        d = self.root / "jobs" / self._id(jid, "ftjob-")
        if not (d / "job.json").is_file():
            raise TuneError(f"no such job: {jid}")
        return d

    def job(self, jid: str) -> dict:
        return json.loads((self._dir(jid) / "job.json").read_text())

    def jobs(self) -> list[dict]:
        out = [json.loads(p.read_text()) for p in (self.root / "jobs").glob("ftjob-*/job.json")]
        return sorted(out, key=lambda j: (j["created_at"], j["id"]), reverse=True)

    def events(self, jid: str) -> list[dict]:
        return read_jsonl(self._dir(jid) / "events.jsonl")

    def metrics(self, jid: str) -> list[dict]:
        return read_jsonl(self._dir(jid) / "metrics.jsonl")

    def _save(self, job: dict) -> dict:
        atomic_write(self.root / "jobs" / job["id"] / "job.json", json.dumps(job, indent=2) + "\n")
        return job

    def _event(self, jid: str, message: str, level: str = "info", **data) -> None:
        rec = {"id": "ftevent-" + uuid.uuid4().hex[:16], "object": "fine_tuning.job.event", "created_at": int(time.time()),
               "level": level, "message": message}
        if data:
            rec["data"] = data
        append_jsonl(self.root / "jobs" / jid / "events.jsonl", rec)

    def _rows(self, training_file: str, validation_file: str | None, seed: int) -> tuple[list, list, bool]:
        train, _ = check_rows(self.file_path(training_file).read_text("utf-8"), name=training_file)
        if validation_file:
            valid, _ = check_rows(self.file_path(validation_file).read_text("utf-8"), name=validation_file)
            return train, valid, False
        train, valid = split_rows(train, seed)
        return train, valid, True

    def _check_model(self, model: str | None) -> None:
        base = self.base()
        if model and model not in ("default", base["model_id"], base["hash"]):
            raise TuneError(f"this bundle's base is {base['model_id']}; a job cannot train {model!r}. "
                            "Crafts are pinned to one base")

    def estimate(self, training_file: str, *, validation_file: str | None = None, hyperparameters: dict | None = None,
                 model: str | None = None) -> dict:
        """What a job would do, before it runs: steps, checkpoints, and time and memory from earlier jobs here."""
        self._check_model(model)
        seed = (hyperparameters or {}).get("seed", 0)
        train, valid, auto_split = self._rows(training_file, validation_file, seed if isinstance(seed, int) else 0)
        s, auto = resolve_settings(hyperparameters, len(train))
        chars = sum(len(m.get("content") or "") for r in train for m in r["messages"])
        est = {"object": "fine_tuning.job.estimate", "train_rows": len(train), "valid_rows": len(valid),
               "auto_holdout": auto_split, "steps": s["steps"], "checkpoints": math.ceil(s["steps"] / s["checkpoint_steps"]),
               "approx_trained_tokens": int(chars // 4 * s["steps"] * s["batch_size"] / len(train)),
               "hyperparameters": _public(s), "auto": auto, "seconds": None, "peak_memory_gb": None,
               "basis": "no earlier job on this machine for this base; time and memory are unknown until one has run"}
        past = [h for h in read_jsonl(self.root / "history.jsonl") if h.get("base") == self.base()["hash"] and h.get("tokens_per_second")]
        if past:
            h = past[-1]
            est["seconds"] = round(h.get("overhead_s", 0.0) + est["approx_trained_tokens"] / h["tokens_per_second"], 1)
            est["peak_memory_gb"] = h.get("peak_memory_gb")
            est["basis"] = (f"job {h['job']} on this machine: {h['tokens_per_second']:.0f} tokens/s at batch size "
                            f"{h['batch_size']}, max_seq_length {h['max_seq_length']}; token counts here are characters/4")
        return est

    def create_job(self, training_file: str, *, validation_file: str | None = None, hyperparameters: dict | None = None,
                   suffix: str = "", model: str | None = None, domains: list | None = None) -> dict:
        self._check_model(model)
        name = (suffix or "tuned").lower()
        doc_ok = len(name) <= 64 and name[:1].isalnum() and all(c.isalnum() or c in "._-" for c in name) and name.isascii()
        if not doc_ok:
            raise TuneError("suffix becomes the craft's name: lower-case letters, digits, . _ - and at most 64 characters")
        seed = (hyperparameters or {}).get("seed", 0)
        train, valid, auto_split = self._rows(training_file, validation_file, seed if isinstance(seed, int) else 0)
        s, auto = resolve_settings(hyperparameters, len(train))
        jid = "ftjob-" + uuid.uuid4().hex[:16]
        d = self.root / "jobs" / jid
        (d / "data").mkdir(parents=True)
        for split, rows in (("train", train), ("valid", valid)):
            (d / "data" / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        base = self.base()
        job = {"id": jid, "object": "fine_tuning.job", "created_at": int(time.time()), "finished_at": None,
               "model": base["model_id"], "base": base, "fine_tuned_model": None, "status": "queued",
               "training_file": training_file, "validation_file": validation_file, "auto_holdout": auto_split,
               "train_rows": len(train), "valid_rows": len(valid), "suffix": name, "domains": list(domains or []),
               "method": {"type": "supervised", "supervised": {"hyperparameters": _public(s)}}, "auto": auto,
               "settings": s, "result_files": [], "trained_tokens": None, "error": None, "craft": None, "gated": False}
        self._save(job)
        self._event(jid, f"Created: {len(train)} training rows, {len(valid)} validation rows"
                         + (" held out automatically" if auto_split else "") + f", {s['steps']} steps")
        return job

    def create_reward_job(self, tasks: list[dict] | str, reward_cmd: list[str], *, val_tasks: list[dict] | str | None = None,
                          hyperparameters: dict | None = None, suffix: str = "", domains: list | None = None,
                          resume_adapter_file: str | None = None) -> dict:
        """A job that learns from rewards instead of example answers.

        `tasks` are prompts without answers; `reward_cmd` is a command (a list; "{rollouts}" and "{rewards}" are
        replaced by file paths) that scores the model's answers. Validation tasks are never trained on: when
        none are given, a tenth of the tasks (at least one) is set aside. A checkpoint's score is the mean
        reward of its greedy answers to them."""
        name = (suffix or "rewarded").lower()
        if not (len(name) <= 64 and name[:1].isalnum() and name.isascii() and all(c.isalnum() or c in "._-" for c in name)):
            raise TuneError("suffix becomes the craft's name: lower-case letters, digits, . _ - and at most 64 characters")
        if not isinstance(reward_cmd, list) or not reward_cmd or not all(isinstance(a, str) for a in reward_cmd):
            raise TuneError("reward_cmd must be a list of strings")
        if not any("{rollouts}" in a for a in reward_cmd) or not any("{rewards}" in a for a in reward_cmd):
            raise TuneError("reward_cmd must contain {rollouts} and {rewards}")
        tasks = check_tasks(tasks) if isinstance(tasks, str) else check_tasks("".join(json.dumps(t) + "\n" for t in tasks))
        seed = (hyperparameters or {}).get("seed", 0)
        auto_split = val_tasks is None
        if auto_split:
            if len(tasks) < 2:
                raise TuneError("a reward job needs at least 2 tasks: one to train on and one held out")
            tasks, val = split_rows(tasks, seed if isinstance(seed, int) else 0)
        else:
            val = check_tasks(val_tasks, name="val_tasks") if isinstance(val_tasks, str) else check_tasks(
                "".join(json.dumps(t) + "\n" for t in val_tasks), name="val_tasks")
            clash = {t["id"] for t in tasks} & {t["id"] for t in val}
            if clash:
                raise TuneError(f"validation tasks must not be training tasks: {sorted(clash)[:3]}")
        s, auto = resolve_reward_settings(hyperparameters, len(tasks))
        jid = "ftjob-" + uuid.uuid4().hex[:16]
        d = self.root / "jobs" / jid
        (d / "data").mkdir(parents=True)
        for fname, rows in (("train.jsonl", tasks), ("valid.jsonl", val)):
            (d / "data" / fname).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        base = self.base()
        job = {"id": jid, "object": "fine_tuning.job", "created_at": int(time.time()), "finished_at": None,
               "model": base["model_id"], "base": base, "fine_tuned_model": None, "status": "queued",
               "training_file": None, "validation_file": None, "auto_holdout": auto_split,
               "train_rows": len(tasks), "valid_rows": len(val), "suffix": name, "domains": list(domains or []),
               "method": {"type": "reward", "reward": {"hyperparameters": _public(s), "reward_cmd": reward_cmd}}, "auto": auto,
               "settings": s, "reward_cmd": reward_cmd, "resume_adapter_file": resume_adapter_file,
               "result_files": [], "trained_tokens": None, "error": None, "craft": None, "gated": False}
        self._save(job)
        self._event(jid, f"Created: {len(tasks)} tasks to practise on, {len(val)} held out for scoring checkpoints, "
                         f"{s['steps']} steps of {s['prompts_per_step']} tasks x {s['group_size']} answers")
        return job

    def cancel(self, jid: str) -> dict:
        d = self._dir(jid)
        job = self.job(jid)
        if job["status"] in FINAL:
            return job
        (d / "cancel").touch()
        if job["status"] == "queued":  # nothing is running it: settle it here
            with file_lock(d / ".lock"):
                job = self.job(jid)
                if job["status"] == "queued":
                    return self._finish(job, "cancelled", "Cancelled before it started")
        return job

    def next_queued(self) -> dict | None:
        q = [j for j in self.jobs() if j["status"] == "queued"]
        return min(q, key=lambda j: (j["created_at"], j["id"])) if q else None

    def recover(self) -> list[str]:
        """After a crash: a job still marked running has no trainer any more. Mark it failed."""
        out = []
        with file_lock(self.root / ".run.lock"):
            for j in self.jobs():
                if j["status"] == "running":
                    self._finish(j, "failed", "The service stopped while this job was running", error="interrupted")
                    out.append(j["id"])
        return out

    def _finish(self, job: dict, status: str, message: str, *, error: str | None = None) -> dict:
        job["status"], job["finished_at"] = status, int(time.time())
        if error:
            job["error"] = {"code": error, "message": message}
        self._save(job)
        self._event(job["id"], message, "error" if status == "failed" else "info")
        return job

    # ---- running a job

    def trainer_spec(self, job: dict) -> dict:
        d, s, t = self.root / "jobs" / job["id"], job["settings"], self.cfg.train
        if job["method"]["type"] == "reward":
            return {"model": self.cfg.base_path, "out": str(d / "checkpoints"), "metrics": str(d / "metrics.jsonl"),
                    "tasks": str(d / "data" / "train.jsonl"), "val_tasks": str(d / "data" / "valid.jsonl"),
                    "reward_cmd": list(job["reward_cmd"]), "resume_adapter_file": job.get("resume_adapter_file"),
                    # Every sampled answer and its score stay in the job's rollouts/ folder when this is set.
                    "keep_rollouts": os.environ.get("SOMA_TUNE_KEEP_ROLLOUTS", "") not in ("", "0"),
                    "lora_keys": list(t["lora_keys"]), "lora_scale": lora_scale(s),
                    **{k: s[k] for k in ("steps", "prompts_per_step", "group_size", "max_new_tokens", "temperature",
                                         "learning_rate", "normalize_advantage", "checkpoint_steps", "lora_rank",
                                         "lora_dropout", "num_layers", "max_seq_length", "seed")}}
        return {"model": self.cfg.base_path, "data": str(d / "data"), "out": str(d / "checkpoints"),
                "metrics": str(d / "metrics.jsonl"), "iters": s["steps"], "batch_size": s["batch_size"],
                "learning_rate": s["learning_rate"] * s["learning_rate_multiplier"], "lr_scheduler": s["lr_scheduler"],
                "warmup_ratio": s["warmup_ratio"], "weight_decay": s["weight_decay"],
                "checkpoint_steps": s["checkpoint_steps"], "report_steps": max(1, min(10, s["checkpoint_steps"])),
                "overlong_row_behavior": s["overlong_row_behavior"], "max_seq_length": s["max_seq_length"],
                "num_layers": s["num_layers"], "seed": s["seed"], "lora_keys": list(t["lora_keys"]),
                "lora_rank": s["lora_rank"], "lora_scale": lora_scale(s), "lora_dropout": s["lora_dropout"]}

    def run_job(self, jid: str) -> dict:
        """Run one queued job to its end, in this process. One job at a time per bundle."""
        with file_lock(self.root / ".run.lock"):
            d = self._dir(jid)
            with file_lock(d / ".lock"):
                job = self.job(jid)
                if job["status"] != "queued":
                    return job
                if self.base()["hash"] != job["base"]["hash"]:
                    return self._finish(job, "failed", "The bundle's base changed after this job was created", error="base_changed")
                job["status"], job["started_at"] = "running", int(time.time())
                self._save(job)
            try:
                return self._run(job, d)
            except TuneError as e:
                return self._finish(self.job(jid), "failed", str(e), error="failed")

    def _run(self, job: dict, d: Path) -> dict:
        jid, s, t = job["id"], job["settings"], self.cfg.train
        spec = self.trainer_spec(job)
        atomic_write(d / "spec.json", json.dumps(spec, indent=2) + "\n")
        reward = job["method"]["type"] == "reward"
        fill = {"python": t["python"], "trainer": str(GRPO_TRAINER if reward else TRAINER), "spec": str(d / "spec.json")}
        argv = [a.format(**fill) for a in shlex.split(t["reward_command"] if reward else t["command"])]
        self._event(jid, "Training started")
        t0 = time.monotonic()
        watch = _Watch(d / "metrics.jsonl", s.get("early_stopping_patience"))
        stopped = None
        with open(d / "train.log", "ab") as log:
            try:
                proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            except OSError as e:
                raise TuneError(f"could not start the trainer: {e}") from e
            try:
                while True:
                    code = proc.poll()
                    for rec in watch.read():
                        self._on_metric(jid, rec, watch)
                    if code is not None:
                        break
                    if (d / "cancel").exists():
                        stopped = "cancelled"
                    elif watch.exhausted():
                        stopped = "early"
                    elif time.monotonic() - t0 > float(t["timeout_s"]):
                        stopped = "timeout"
                    if stopped:
                        _stop(proc)
                        for rec in watch.read():
                            self._on_metric(jid, rec, watch)
                        break
                    time.sleep(float(t["poll_s"]))
            finally:
                if proc.poll() is None:
                    _stop(proc)
        seconds = round(time.monotonic() - t0, 1)
        job = self.job(jid)
        job["seconds"] = seconds
        job["trained_tokens"] = watch.trained_tokens or None
        if watch.data:
            job["data"] = watch.data
        if stopped == "cancelled":
            return self._finish(job, "cancelled", "Cancelled")
        if stopped == "timeout":
            return self._finish(job, "failed", f"The trainer ran longer than timeout_s = {t['timeout_s']}", error="timeout")
        if stopped is None and proc.returncode != 0:
            tail = _tail(d / "train.log")
            return self._finish(job, "failed", f"The trainer exited with code {proc.returncode}: {tail}", error="trainer_failed")

        ckpts = self._checkpoints(d, watch, s, finished=stopped is None)
        if not ckpts:
            return self._finish(job, "failed", "The trainer wrote no checkpoint", error="no_checkpoint")
        scored = [c for c in ckpts if c["val_loss"] is not None]
        best = min(scored, key=lambda c: (c["val_loss"], c["step"])) if scored else ckpts[-1]
        for c in ckpts:
            c["best"] = c is best
        if stopped == "early":
            self._event(jid, f"Stopped early at step {watch.last_val_step}: no new best validation loss in "
                             f"{s['early_stopping_patience']} evaluations")
        if self.cfg.keep_checkpoints == "best":
            for c in ckpts:
                if c is not best:
                    (d / "checkpoints" / c["file"]).unlink(missing_ok=True)
            ckpts = [best]
        atomic_write(d / "checkpoints.json", json.dumps(ckpts, indent=2) + "\n")
        craft = self.package(jid, best["step"])
        job = self.job(jid)
        job.update(seconds=seconds, trained_tokens=watch.trained_tokens or None, stopped_early=stopped == "early",
                   result_files=[c["id"] for c in ckpts], best_checkpoint=best["id"],
                   baseline_val_loss=watch.vals.get(0), best_val_loss=best["val_loss"])
        if reward:
            job.update(baseline_val_reward=None if watch.vals.get(0) is None else round(1 - watch.vals[0], 6),
                       best_val_reward=None if best["val_loss"] is None else round(1 - best["val_loss"], 6))
        if watch.data:
            job["data"] = watch.data
        if watch.tokens_per_second and not reward:
            append_jsonl(self.root / "history.jsonl", {
                "job": jid, "base": job["base"]["hash"], "ts": now(), "tokens_per_second": watch.tokens_per_second,
                "peak_memory_gb": watch.peak_memory_gb, "batch_size": s["batch_size"], "max_seq_length": s["max_seq_length"],
                "overhead_s": round(max(0.0, seconds - watch.trained_tokens / watch.tokens_per_second), 1)})
        show = (lambda v: f"reward {1 - v:.4f}") if reward else (lambda v: f"loss {v:.4f}")
        note = f"Best checkpoint: step {best['step']}" + (f", validation {show(best['val_loss'])}" if best["val_loss"] is not None else "")
        if watch.vals.get(0) is not None and best["val_loss"] is not None:
            note += f" (before training: {show(watch.vals[0]).split(' ', 1)[1]})"
            if reward and best["val_loss"] >= watch.vals[0]:
                note += ". No checkpoint beat the bare base on the held-out tasks"
        self._event(jid, note)
        return self._finish(job, "succeeded", f"Packaged {craft.name} ({job['fine_tuned_model'][:19]}…). It has no receipt yet: "
                                               "gate it with `soma promote` before it goes live")

    def _on_metric(self, jid: str, rec: dict, watch: "_Watch") -> None:
        if rec.get("kind") == "data":
            dropped = sum(rec.get(k, {}).get("dropped", 0) for k in ("train", "valid"))
            if dropped:
                self._event(jid, f"{dropped} rows longer than max_seq_length were dropped", "warn")
        elif rec.get("kind") == "val" and "val_reward" in rec:
            self._event(jid, f"Step {rec['step']}: validation reward {rec['val_reward']:.4f}"
                             + (f", {rec['solved']}/{rec['tasks']} solved" if "solved" in rec else ""),
                        data={"step": rec["step"], "val_reward": rec["val_reward"]})
        elif rec.get("kind") == "val":
            self._event(jid, f"Step {rec['step']}: validation loss {rec['val_loss']:.4f}", data={"step": rec["step"], "val_loss": rec["val_loss"]})
        elif rec.get("kind") == "train" and "mean_reward" in rec:
            self._event(jid, f"Step {rec['step']}: mean reward {rec['mean_reward']:.4f}, {rec.get('groups_with_signal', '?')}/"
                             f"{rec.get('groups', '?')} groups had something to learn from",
                        data={"step": rec["step"], "mean_reward": rec["mean_reward"]})

    def _checkpoints(self, d: Path, watch: "_Watch", s: dict, *, finished: bool) -> list[dict]:
        """Numbered checkpoints on disk, each paired with the validation loss measured closest before it.

        The default trainer measures just before a step, so a checkpoint written after step N is paired with
        the loss at step N-1 (`val_step`). A trainer that measures at N exactly is paired exactly."""
        out_dir, k = d / "checkpoints", s["checkpoint_steps"]
        steps = {}
        for p in out_dir.glob("*_adapters.safetensors"):
            head = p.name.split("_", 1)[0]
            if head.isdigit():
                steps[int(head)] = p.name
        final = out_dir / "adapters.safetensors"
        if finished and final.is_file() and s["steps"] not in steps:
            name = f"{s['steps']:07d}_adapters.safetensors"
            shutil.copy(final, out_dir / name)
            steps[s["steps"]] = name
        out = []
        for step in sorted(steps):
            near = [v for v in watch.vals if step - k < v <= step and v > 0]
            vstep = max(near) if near else None
            train = [m for m in watch.train if m["step"] <= step]
            out.append({"id": f"ftckpt-{d.name[6:]}-{step}", "object": "fine_tuning.job.checkpoint", "step": step,
                        "file": steps[step], "bytes": (out_dir / steps[step]).stat().st_size,
                        "val_loss": watch.vals[vstep] if vstep is not None else None, "val_step": vstep,
                        "train_loss": train[-1]["train_loss"] if train else None})
        return out

    def checkpoints(self, jid: str) -> list[dict]:
        p = self._dir(jid) / "checkpoints.json"
        return json.loads(p.read_text()) if p.is_file() else []

    # ---- the result

    def package(self, jid: str, step: int | None = None) -> Path:
        """Package one checkpoint of a job (the best one by default) as a craft, and record it on the job."""
        d, job = self._dir(jid), self.job(jid)
        ckpts = self.checkpoints(jid)
        pick = next((c for c in ckpts if (c["best"] if step is None else c["step"] == step)), None)
        if not pick:
            raise TuneError(f"job {jid} has no checkpoint" + (f" at step {step}" if step is not None else ""))
        src, cfg_file = d / "checkpoints" / pick["file"], d / "checkpoints" / "adapter_config.json"
        if not src.is_file() or not cfg_file.is_file():
            raise TuneError(f"checkpoint files of step {pick['step']} are gone")
        ac = json.loads(cfg_file.read_text())
        lp = ac.get("lora_parameters") or {}
        from soma_contract.rules import LORA_TARGETS
        keys = lp.get("keys") or []
        if not keys or any(k.rsplit(".", 1)[-1] not in LORA_TARGETS for k in keys):
            raise TuneError(f"the adapter targets {keys or 'every linear layer'}; a craft may only adapt "
                            f"{', '.join(LORA_TARGETS)} (CONTRACT.md v0.2 F)")
        s, base, name = job["settings"], job["base"], job["suffix"]
        reward = job["method"]["type"] == "reward"
        rank = int(lp.get("rank", s["lora_rank"]))
        rs = s["lora_variant"] == "rslora"
        alpha = float(lp.get("scale", lora_scale(s))) * (math.sqrt(rank) if rs else rank)
        out = d / f"{name}.craft"
        shutil.rmtree(out, ignore_errors=True)
        (out / "adapters").mkdir(parents=True)
        shutil.copy(src, out / "adapters" / "adapters.safetensors")
        shutil.copy(cfg_file, out / "adapters" / "adapter_config.json")
        roles = {"adapters/adapters.safetensors": "weights", "adapters/adapter_config.json": "config"}
        layers = ac.get("num_layers", s["num_layers"])
        doc = {
            "schema": "soma.craft/0.2", "name": name, "version": "0.1.0", "kind": "lora",
            "description": (f"Reinforced on {job['train_rows']} tasks scored by a reward command" if reward else
                            f"Fine-tuned on {job['train_rows']} rows") + f"; checkpoint at step {pick['step']} of job {jid}",
            "license": self.cfg.license, "created_at": now(), "base": base,
            "adapter": {"format": "mlx-lora", "rank": rank, "alpha": alpha, "target_modules": list(keys),
                        "layers": "all" if layers == -1 else f"last {layers}", "fused": False,
                        "scaling": "rslora" if rs else "standard"},
            "files": [dict(f, role=roles.get(f["path"], "doc")) for f in sc.build_craft_files(out)],
            "router": {"domains": list(job.get("domains") or []), "exclusive_group": name},
            "provenance": {"method": "lora-grpo" if reward else "lora-sft", "tool": f"soma-harness {_VERSION} (soma tune)",
                           "data": (f"{job['train_rows']} tasks; the model's own answers, scored by a reward command (not included)"
                                    if reward else f"{job['train_rows']} chat rows supplied by the user (not included)"),
                           "data_hash": sc.hash_bytes((d / "data" / "train.jsonl").read_bytes()),
                           "recipe_hash": sc.hash_bytes(sc.canonical_json(_public(s)))},
            "ext": {"soma_tune": {"job": jid, "step": pick["step"], "val_loss": pick["val_loss"], "steps": s["steps"]}},
        }
        if reward and pick["val_loss"] is not None:
            doc["ext"]["soma_tune"]["val_reward"] = round(1 - pick["val_loss"], 6)
        if doc["ext"]["soma_tune"]["val_loss"] is None:
            del doc["ext"]["soma_tune"]["val_loss"]
        sc.validate(doc, "craft")
        (out / "craft.toml").write_text(tomli_w.dumps(doc))
        verified = sc.verify_craft_dir(out, base_hash=base["hash"])
        job["craft"], job["fine_tuned_model"] = str(out), sc.content_hash(verified)
        job["packaged_step"] = pick["step"]
        self._save(job)
        return out


def _public(s: dict) -> dict:
    """The settings as a job reports them: what was asked for or chosen, without derived bookkeeping."""
    return {k: v for k, v in s.items() if k != "steps_per_epoch"}


class _Watch:
    """Follows a trainer's metrics file while it runs, and decides when patience has run out."""

    def __init__(self, path: Path, patience: int | None):
        self.path, self.patience, self.pos = path, patience, 0
        self.vals: dict[int, float] = {}
        self.train: list[dict] = []
        self.data: dict | None = None
        self.best, self.stale, self.last_val_step = None, 0, None
        self.trained_tokens, self.tokens_per_second, self.peak_memory_gb = 0, None, None
        self._rates: list[float] = []

    def read(self) -> list[dict]:
        if not self.path.is_file():
            return []
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            chunk = f.read()
        end = chunk.rfind(b"\n") + 1  # leave a half-written last line for the next read
        self.pos += end
        out = []
        for line in chunk[:end].splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            kind = rec.get("kind")
            if kind == "val" and isinstance(rec.get("val_loss"), (int, float)) and isinstance(rec.get("step"), int):
                step, loss = rec["step"], float(rec["val_loss"])
                self.vals[step], self.last_val_step = loss, step
                if step > 0 and math.isfinite(loss):  # step 0 is the bare base: a reference, not a candidate
                    if self.best is None or loss < self.best:
                        self.best, self.stale = loss, 0
                    else:
                        self.stale += 1
            elif kind == "train" and isinstance(rec.get("step"), int):
                self.train.append(rec)
                self.trained_tokens = int(rec.get("trained_tokens") or self.trained_tokens)
                if rec.get("tokens_per_second"):
                    self._rates.append(float(rec["tokens_per_second"]))
                    self.tokens_per_second = sorted(self._rates)[len(self._rates) // 2]
                if rec.get("peak_memory_gb"):
                    self.peak_memory_gb = float(rec["peak_memory_gb"])
            elif kind == "data":
                self.data = {k: v for k, v in rec.items() if k != "kind"}
            elif kind == "done" and rec.get("peak_memory_gb"):
                self.peak_memory_gb = float(rec["peak_memory_gb"])
            out.append(rec)
        return out

    def exhausted(self) -> bool:
        return bool(self.patience) and self.stale >= self.patience


def _stop(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def _tail(path: Path, n: int = 400) -> str:
    try:
        return path.read_text("utf-8", "replace").strip()[-n:]
    except OSError:
        return ""


__all__ = ["Tune", "TuneConfig", "TuneError", "check_rows", "resolve_settings", "split_rows", "write_default_config"]

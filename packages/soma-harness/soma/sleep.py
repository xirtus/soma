# SPDX-License-Identifier: GPL-3.0-or-later
"""`soma sleep`: the nightly cycle that turns a day of verified work into a gated craft.

    mine      verified wins and failures since the last night, from the experience log
    practice  fresh tasks of the kinds that failed (seeded generators), attempted by the model itself;
              a verified answer is kept, otherwise the generator's own checked solution stands in
    dataset   tonight's rows plus a replay sample of every earlier night
    train     a LoRA on the frozen base (any trainer command; mlx_lm.lora by default)
    gate      the held-out suite on the bare base and on base + candidate, composed into a receipt
    flip      a new epoch only if the candidate beats the base and the craft it would replace

Everything a night makes lives in `<bundle>/sleep/`. Nothing live changes until the final atomic flip,
and a rejected candidate leaves the bundle exactly as it was.

Model servers are started and stopped here, one at a time, so a 16 GB machine never holds two models.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import tomli_w

import soma_contract as sc

from . import __version__ as _VERSION
from .bundle import Bundle
from .critic import WorldModelCritic
from .models import Endpoint, ModelRouter
from .orchestrator import Soma
from .plasticity import PlasticityStore
from .practice import PracticeError, TaskRunner, category, derive_seed, load_evals, reference_reply
from .util import append_jsonl, atomic_write, file_lock, now, read_jsonl
from .verify import CommandVerifier

PHASES = ("mine", "practice", "dataset", "train", "gate")

DEFAULT_TOML = '''# soma sleep: the nightly self-improvement cycle. Paths may use ~.
evals_dir = "{evals_dir}"      # the repo's evals/ directory (soma_evals + tasks)
base_path = "{base_path}"      # weights of the bundle's base model, as the server and trainer load them
craft_name = "nightly"
license = "Apache-2.0"
domains = ["rust"]

[serve]   # started and stopped by the cycle; {{base}} {{port}} {{adapter}} are filled in
command = "{python} -m mlx_lm server --model {{base}} --port {{port}}"
adapter_args = "--adapter-path {{adapter}}"
port = 8091
model = "default_model"

[train]   # {{base}} {{data}} {{out}} {{iters}} {{resume}} {{lora_config}} and every key of this table are filled in
command = "{python} -m mlx_lm lora --train -c {{lora_config}} --model {{base}} --data {{data}} --adapter-path {{out}} --iters {{iters}} --batch-size {{batch_size}} --num-layers {{num_layers}} --learning-rate {{learning_rate}} --max-seq-length {{max_seq_length}} --mask-prompt --steps-per-eval 100 --val-batches 1 {{resume}}"
resume_args = "--resume-adapter-file {{adapter}}/adapters.safetensors"
resume = false
epochs = 3            # passes over tonight's rows; iters = epochs * rows / batch_size, within the bounds below
min_iters = 60
max_iters = 600
batch_size = 1
num_layers = 8
learning_rate = 1e-4
# LoRA on these modules of each of the last num_layers blocks, written to {{lora_config}} for the trainer.
# The contract (v0.2, rule lora-targets) allows only q/k/v/o and gate/up/down projections; without explicit
# keys mlx-lm adapts every linear layer, MoE routers and embeddings included, and the night fails.
lora_keys = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
lora_rank = 8
lora_scale = 20.0     # s in y = Wx + s*B(Ax); the craft records alpha = s * rank
lora_dropout = 0.0
max_seq_length = 2048

[practice]
per_failure = 4       # fresh tasks generated for each failure
max_tasks = 40
attempts = 1          # tries by the model per practice task before the reference solution stands in (0: never try)
temperature = 0.8     # for tries after the first
use_reference = true  # false: train only on answers the model itself got right
max_tokens = 1024

[replay]
ratio = 0.5           # share of the training set drawn from earlier nights, when there are any

[gate]
min_delta = 0.05
max_regression = 0.0
metric = "pass_rate"
max_tokens = 1024
jobs = 1
[gate.families]       # held-out tasks per generator family, seeded from a secret kept in this bundle
struct-layout = 12
frame = 12
'''


class SleepError(RuntimeError):
    pass


STANDARD_LORA_KEYS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                      "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def lora_targets(lora_parameters: dict) -> list[str]:
    """The modules an adapter trained, from its adapter_config.json lora_parameters, checked against the
    contract (v0.2 rule lora-targets): every one must be a q/k/v/o or gate/up/down projection."""
    from soma_contract.rules import LORA_TARGETS

    keys = lora_parameters.get("keys")
    if not keys:
        raise SleepError("the trainer's adapter_config.json names no LoRA keys, so mlx-lm adapted every linear layer "
                         "(MoE routers and embeddings included), which a craft may not ship. Pass -c {lora_config} in "
                         "[train].command; [train].lora_keys lists the modules")
    bad = [k for k in keys if k.rsplit(".", 1)[-1] not in LORA_TARGETS]
    if bad:
        raise SleepError(f"the adapter targets {bad}; a craft may only adapt {', '.join(LORA_TARGETS)} "
                         "(CONTRACT.md v0.2 F). Fix [train].lora_keys")
    return list(keys)


def _normalize_prompt(text: Any) -> str:
    return " ".join(str(text or "").split()).lower()


def _prompt_matches_holdout(normalized_prompt: str, holdout_prompts: Any) -> bool:
    if not normalized_prompt:
        return False
    for hp in holdout_prompts or ():
        if not hp:
            continue
        if normalized_prompt == hp:
            return True
        if len(hp) >= 24 and hp in normalized_prompt:
            return True
        if len(normalized_prompt) >= 24 and normalized_prompt in hp:
            return True
    return False


@dataclass
class SleepConfig:
    evals_dir: str = ""
    base_path: str = ""
    craft_name: str = "nightly"
    license: str = "Apache-2.0"
    domains: list = field(default_factory=lambda: ["rust"])
    min_rows: int = 4
    seed: int = 0
    serve: dict = field(default_factory=dict)
    train: dict = field(default_factory=dict)
    practice: dict = field(default_factory=dict)
    replay: dict = field(default_factory=dict)
    gate: dict = field(default_factory=dict)

    _DEFAULTS = {
        "serve": {"command": "", "adapter_args": "--adapter-path {adapter}", "port": 8091, "model": "default_model",
                  "ready_timeout_s": 600, "request_timeout_s": 1800},
        "train": {"command": "", "resume_args": "", "resume": False, "epochs": 3, "min_iters": 60, "max_iters": 600,
                  "batch_size": 1, "num_layers": 8, "learning_rate": 1e-4, "max_seq_length": 2048, "timeout_s": 6 * 3600,
                  "lora_keys": list(STANDARD_LORA_KEYS), "lora_rank": 8, "lora_scale": 20.0, "lora_dropout": 0.0},
        "practice": {"per_failure": 4, "max_tasks": 40, "attempts": 1, "temperature": 0.8, "use_reference": True,
                     "max_tokens": 1024, "sandbox": "auto"},
        "replay": {"ratio": 0.5},
        "gate": {"min_delta": 0.05, "max_regression": 0.0, "metric": "pass_rate", "max_tokens": 1024, "jobs": 1,
                 "seed": 0, "families": {"struct-layout": 12, "frame": 12}, "timeout_s": 6 * 3600, "sandbox": "auto"},
    }

    @classmethod
    def load(cls, path: str | Path) -> "SleepConfig":
        p = Path(path)
        if not p.is_file():
            raise SleepError(f"{p} not found: run `soma sleep --init --evals-dir DIR --base-path DIR` first")
        raw = tomllib.loads(p.read_text("utf-8"))
        bad = set(raw) - set(cls.__dataclass_fields__)
        if bad:
            raise SleepError(f"{p.name}: unknown keys {sorted(bad)}")
        cfg = cls(**raw)
        for sect, defaults in cls._DEFAULTS.items():
            got = getattr(cfg, sect)
            unknown = set(got) - set(defaults)
            if unknown:
                raise SleepError(f"{p.name}: unknown keys in [{sect}]: {sorted(unknown)}")
            setattr(cfg, sect, {**defaults, **got})
        for key in ("evals_dir", "base_path"):
            if not getattr(cfg, key):
                raise SleepError(f"{p.name}: {key} is required")
            setattr(cfg, key, str(Path(getattr(cfg, key)).expanduser()))
        for sect in ("serve", "train"):
            if not getattr(cfg, sect)["command"]:
                raise SleepError(f"{p.name}: [{sect}].command is required")
        try:
            min_delta = float(cfg.gate["min_delta"])
            max_regression = float(cfg.gate["max_regression"])
        except (TypeError, ValueError) as e:
            raise SleepError(f"{p.name}: [gate].min_delta and max_regression must be numeric") from e
        if not math.isfinite(min_delta):
            raise SleepError(f"{p.name}: [gate].min_delta must be finite")
        if not math.isfinite(max_regression) or max_regression < 0:
            raise SleepError(f"{p.name}: [gate].max_regression must be finite and >= 0")
        if not str(cfg.gate.get("metric") or "").strip():
            raise SleepError(f"{p.name}: [gate].metric must be non-empty")
        return cfg


def write_default_config(bundle_root: str | Path, *, evals_dir: str, base_path: str) -> Path:
    p = Path(bundle_root) / "sleep.toml"
    if p.exists():
        raise SleepError(f"{p} already exists")
    p.write_text(DEFAULT_TOML.format(evals_dir=evals_dir, base_path=base_path, python=sys.executable))
    return p


# ---------------------------------------------------------------- model server

class Server:
    """One model server process: the base alone, or the base with one adapter. Stopped on exit."""

    def __init__(self, cfg: SleepConfig, *, adapter: str | Path | None = None, log_path: Path | None = None):
        s = cfg.serve
        self.port = int(s["port"])
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.model = s["model"]
        fill = {"base": cfg.base_path, "port": str(self.port), "adapter": str(adapter or "")}
        self.argv = [a.format(**fill) for a in shlex.split(s["command"])]
        if adapter:
            self.argv += [a.format(**fill) for a in shlex.split(s["adapter_args"])]
        self.ready_timeout, self.request_timeout = s["ready_timeout_s"], s["request_timeout_s"]
        self.log_path, self.proc, self._log = log_path, None, None

    def _ensure_port_free(self) -> None:
        """Refuse to start on a pre-bound port so a foreign server can never answer the health poll."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                # SO_REUSEADDR skips TIME_WAIT leftovers from the previous night's server,
                # while still failing if a live listener already owns the port.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", self.port))
        except OSError as e:
            raise SleepError(
                f"port {self.port} is already in use; refusing to score a pre-existing server: {e}"
            ) from e

    def __enter__(self) -> "Server":
        self._ensure_port_free()
        self._log = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        try:
            self.proc = subprocess.Popen(self.argv, stdout=self._log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         start_new_session=True)
        except OSError as e:
            raise SleepError(f"could not start the model server: {e}") from e
        deadline = time.monotonic() + self.ready_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self.__exit__(None, None, None)
                raise SleepError(f"the model server exited with code {self.proc.returncode}; see {self.log_path}")
            try:
                with urllib.request.urlopen(self.url + "/models", timeout=5) as r:
                    if r.status == 200:
                        if self.proc.poll() is not None:
                            self.__exit__(None, None, None)
                            raise SleepError(
                                f"the model server exited with code {self.proc.returncode} while another "
                                f"server answered on port {self.port}; see {self.log_path}"
                            )
                        return self
            except (urllib.error.URLError, OSError):
                time.sleep(0.5)
        self.__exit__(None, None, None)
        raise SleepError(f"the model server was not ready after {self.ready_timeout} s; see {self.log_path}")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=20)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait()
        if self._log not in (None, subprocess.DEVNULL):
            self._log.close()
            self._log = None

    def router(self) -> ModelRouter:
        return ModelRouter([Endpoint("sleep", self.url, model=self.model, roles=["chat", "code"],
                                     timeout_s=self.request_timeout)])


class _Replay:
    """A verifier that hands back a report measured a moment ago, so the gate does not run twice."""

    def __init__(self, report: dict):
        self.report = report

    def run(self, *, endpoint: str, model: str, seed: int = 0) -> dict:
        return self.report


# ---------------------------------------------------------------- the cycle

class Sleep:
    def __init__(self, bundle: Bundle | str | Path, cfg: SleepConfig | None = None, *, say=None):
        self.bundle = bundle if isinstance(bundle, Bundle) else Bundle(bundle)
        self.root = self.bundle.root / "sleep"
        self.root.mkdir(exist_ok=True)
        self.cfg = cfg or SleepConfig.load(self.bundle.root / "sleep.toml")
        self.ev = load_evals(self.cfg.evals_dir)
        self.say = say or (lambda *a: print(*a, flush=True))  # flushed, so a piped log shows progress

    # ---- state

    def state(self) -> dict:
        p = self.root / "state.json"
        return json.loads(p.read_text()) if p.is_file() else {"nights": 0, "last_ts": ""}

    def pool(self) -> list[dict]:
        """Every training row of every earlier night. Rows are verified, so they stay useful after a rejected night."""
        return read_jsonl(self.root / "pool.jsonl")

    def soma(self, models: ModelRouter | None = None) -> Soma:
        return Soma(self.bundle, models or ModelRouter([]))

    def incumbent(self) -> dict | None:
        """The active epoch's craft of our name, if there is one."""
        return next((c for c in self.bundle.active().get("crafts", []) if c["name"] == self.cfg.craft_name), None)

    def incumbent_adapter(self) -> Path | None:
        ref = self.incumbent()
        if not ref:
            return None
        doc = sc.verify_craft_dir(self.bundle.craft_dir(ref), expect_hash=ref["hash"],
                                  base_hash=self.bundle.active()["spine"]["hash"])
        w = next(f["path"] for f in doc["files"] if f["path"].endswith(".safetensors"))
        return (self.bundle.craft_dir(ref) / w).parent

    # ---- held-out gate suite

    def gate_suite(self) -> tuple[Path, list]:
        """Tasks nobody trains on: generator instances seeded from a secret that never leaves this bundle."""
        d = self.root / "gate"
        sp = self.root / "gate.secret"
        if not sp.is_file():
            sp.write_text(secrets.token_hex(32) + "\n")
            sp.chmod(0o600)
        try:
            secret = bytes.fromhex(sp.read_text().strip())
        except ValueError as e:
            raise SleepError(f"{sp} is not valid hex: {e}") from e
        families = {str(fam): int(n) for fam, n in sorted(self.cfg.gate["families"].items())}
        for fam, n in families.items():
            if fam not in self.ev.families.FAMILIES:
                raise SleepError(f"[gate.families]: no generator family {fam!r}")
            if n < 0:
                raise SleepError(f"[gate.families]: negative count for {fam!r}")
        meta = {
            "version": 1,
            "secret_sha256": hashlib.sha256(secret).hexdigest(),
            "families": families,
        }
        meta_path = self.root / "gate.meta.json"
        cached_meta: dict | None = None
        if meta_path.is_file():
            try:
                cached_meta = json.loads(meta_path.read_text("utf-8"))
            except json.JSONDecodeError:
                cached_meta = None
        if not d.is_dir() or cached_meta != meta:
            tmp = self.root / "gate.tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir()
            for fam, n in families.items():
                for i in range(n):
                    seed = self.ev.families.derive_seed(secret, "sleep-gate-v1", fam, i)
                    self.ev.build.write_task(tmp, self.ev.families.FAMILIES[fam](seed))
            if d.exists():
                shutil.rmtree(d)
            tmp.rename(d)
            atomic_write(meta_path, json.dumps(meta, indent=2, sort_keys=True) + "\n")
        tasks = self.ev.task.load_suite(d)
        if not tasks:
            raise SleepError("the gate suite is empty: set [gate.families]")
        return d, tasks

    def _task_prompt_texts(self, task: Any) -> list[str]:
        texts: list[str] = []
        try:
            texts.append(task.prompt_text())
        except OSError:
            pass
        try:
            for msg in self.ev.prompt.build_messages(task):
                if msg.get("role") == "user":
                    texts.append(str(msg.get("content") or ""))
        except Exception:
            pass
        return [t for t in (_normalize_prompt(x) for x in texts) if t]

    def holdout(self) -> dict:
        """Ids, digests, seeds and normalized prompt text that training data must never contain."""
        _, tasks = self.gate_suite()
        public = self.ev.dir / "tasks" / "public"
        if public.is_dir():
            tasks = tasks + self.ev.task.load_suite(public)
        seeds = {(t.source.get("family"), str(t.source.get("seed"))) for t in tasks if t.source.get("origin") == "generator"}
        prompts: set[str] = set()
        for t in tasks:
            prompts.update(self._task_prompt_texts(t))
        return {
            "ids": {t.id for t in tasks},
            "digests": {t.digest() for t in tasks},
            "seeds": seeds,
            "prompts": prompts,
        }

    def held_out(self, tag: dict, hold: dict, *, prompt: str = "") -> bool:
        tag = tag or {}
        if (tag.get("id") in hold["ids"] or tag.get("digest") in hold["digests"]
                or (tag.get("family"), str(tag.get("seed"))) in hold["seeds"]):
            return True
        if prompt:
            norm = _normalize_prompt(prompt)
            if norm and _prompt_matches_holdout(norm, hold.get("prompts", ())):
                return True
        return False

    def fresh_tasks(self, out: Path, family: str, n: int, *, namespace: str, hold: dict, skip_ids: set = frozenset()) -> list:
        """Write `n` new generator tasks of `family` that are neither held out nor already used."""
        gen = self.ev.families.FAMILIES[family]
        tasks, k = [], 0
        while len(tasks) < n and k < n * 20 + 100:
            seed = derive_seed(namespace, family, k)
            k += 1
            spec = gen(seed)
            if (family, str(seed)) in hold["seeds"] or spec["id"] in hold["ids"] or spec["id"] in skip_ids:
                continue
            if (out / spec["id"]).exists():
                continue
            tasks.append(self.ev.task.load_task(self.ev.build.write_task(out, spec)))
        return tasks

    # ---- phase 1: mine

    def mine(self, since: str, hold: dict, until: str = "") -> dict:
        """Verified turns judged in [since, until): wins become training rows, failures become the practice plan.

        The window is on the verdict's time, so a turn judged late is still mined once, and the second in
        which a night starts belongs to the next night.
        """
        log = self.soma().log
        turns = {r["id"]: r for r in log.read(kind="turn")}
        last = {}
        for verdict in log.read(kind="verdict", since=since or None):
            turn = turns.get(verdict.get("ref"))
            if not turn or (until and verdict["ts"] >= until):
                continue
            if turn["data"].get("origin") == "practice":
                continue  # a night's own practice goes straight into the pool
            last[turn["id"]] = (turn, verdict)
        wins, failures, skipped = [], {}, {"held_out": 0}
        for turn, verdict in last.values():
            d = turn["data"]
            tag = d.get("task") or {}
            if self.held_out(tag, hold, prompt=str(d.get("prompt") or "")):
                skipped["held_out"] += 1
                continue
            if verdict["data"].get("passed"):
                msgs = ([{"role": "system", "content": d["system"]}] if d.get("system") else []) + [
                    {"role": "user", "content": d["prompt"]}, {"role": "assistant", "content": d["response"]}]
                wins.append(_row(msgs, source="win", category=category(tag) if tag else "untagged", task=tag.get("id"),
                                 turn=turn["id"]))
            else:
                cat = category(tag) if tag else "untagged"
                failures.setdefault(cat, []).append({"turn": turn["id"], "task": tag.get("id"),
                                                     "failure": verdict["data"].get("failure")})
        return {"wins": wins, "failures": failures, "skipped": skipped}

    # ---- phase 2: practice

    def plan_practice(self, night: Path, failures: dict, hold: dict, night_id: str) -> tuple[list, dict]:
        p = self.cfg.practice
        fams_raw = {c: len(failures[c]) for c in sorted(failures) if c in self.ev.families.FAMILIES}
        fams = [c for c, _ in curiosity_order_failures(self.bundle.root, fams_raw, holdout=hold)]
        no_generator = {c: len(v) for c, v in failures.items() if c not in fams_raw}
        want = {c: len(failures[c]) * int(p["per_failure"]) for c in fams}
        while sum(want.values()) > int(p["max_tasks"]):  # trim the largest category first
            big = max(want, key=lambda c: (want[c], c))
            want[big] -= 1
        used = {r.get("task") for r in self.pool()}
        out = night / "practice"
        out.mkdir(exist_ok=True)
        tasks = []
        for c in fams:
            tasks += [(c, t) for t in self.fresh_tasks(out, c, want[c], namespace=f"practice:{night_id}", hold=hold,
                                                       skip_ids=used)]
        return tasks, no_generator

    def practice(self, runner: TaskRunner | None, tasks: list) -> tuple[list, dict]:
        """Self-play on the practice tasks. Returns training rows and a per-category tally."""
        p = self.cfg.practice
        rows, tally = [], {}
        for i, (cat, task) in enumerate(tasks):
            t = tally.setdefault(cat, {"tasks": 0, "self": 0, "reference": 0, "dropped": 0})
            t["tasks"] += 1
            row = None
            for k in range(int(p["attempts"]) if runner else 0):
                a = runner.attempt(task, origin="practice", temperature=0.0 if k == 0 else float(p["temperature"]), seed=k)
                if a.passed:
                    row = _row(a.messages + [{"role": "assistant", "content": a.reply}], source="self", category=cat,
                               task=task.id, turn=a.turn_id, passed=True)
                    break
            if row is None and p["use_reference"]:
                ref = reference_reply(self.ev, task)
                if ref:
                    row = _row(self.ev.prompt.build_messages(task) + [{"role": "assistant", "content": ref}],
                               source="reference", category=cat, task=task.id, passed=True)
            if row:
                rows.append(row)
                t[row["source"]] += 1
            else:
                t["dropped"] += 1
            self.say(f"  practice {i + 1}/{len(tasks)} {task.id}: {row['source'] if row else 'dropped'}")
        return rows, tally

    # ---- phase 3: dataset

    def build_dataset(self, night: Path, new_rows: list, night_id: str) -> dict:
        pool = self.pool()
        seen = {r["id"] for r in pool}
        fresh, ids = [], set()
        for r in new_rows:
            if r["id"] not in seen and r["id"] not in ids:
                ids.add(r["id"])
                fresh.append(r)
        ratio = float(self.cfg.replay["ratio"])
        if not 0 <= ratio < 1:
            raise SleepError("[replay].ratio must be in [0, 1)")
        rng = random.Random(f"{self.cfg.seed}:{night_id}")
        want = int(round(len(fresh) * ratio / (1 - ratio)))
        replay = rng.sample(pool, min(want, len(pool)))
        rng.shuffle(fresh)
        n_valid = max(1, len(fresh) // 10) if len(fresh) > 1 else 0
        valid, train = fresh[:n_valid], fresh[n_valid:] + replay
        if not valid and replay:
            # Borrow a disjoint replay row rather than copying a training row into validation.
            valid = [replay.pop()]
            train = fresh[n_valid:] + replay
        rng.shuffle(train)
        data = night / "data"
        data.mkdir(exist_ok=True)
        for name, rows in (("train", train), ("valid", valid)):
            (data / f"{name}.jsonl").write_text(
                "".join(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n" for r in rows))
        (night / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in fresh))
        sources = {}
        for r in fresh:
            sources[r["source"]] = sources.get(r["source"], 0) + 1
        return {"dir": str(data), "new_rows": len(fresh), "replay_rows": len(replay), "train_rows": len(train),
                "valid_rows": len(valid), "sources": sources, "fresh": fresh}

    # ---- phase 4: train and package

    def train(self, night: Path, n_train: int) -> tuple[Path, dict]:
        return run_trainer(self.cfg.train, self.cfg.base_path, night, n_train,
                           resume_adapter=self.incumbent_adapter() if self.cfg.train["resume"] else None)

    def package(self, night: Path, adapter: Path, version: str, dataset: dict, train_info: dict) -> Path:
        cfg = self.cfg
        inc = self.incumbent()
        parents = ([{"name": inc["name"], "version": inc["version"], "hash": inc["hash"]}]
                   if inc and train_info.get("resumed_from") else None)
        return package_lora_craft(
            night / f"{cfg.craft_name}.craft", adapter, name=cfg.craft_name, version=version,
            description=f"Nightly craft from {dataset['new_rows']} verified rows and {dataset['replay_rows']} replayed",
            license=cfg.license, base=self.bundle.active()["spine"],
            router={"domains": list(cfg.domains), "exclusive_group": cfg.craft_name},
            provenance={"method": "soma-sleep-sft", "tool": f"soma-harness {_VERSION}",
                        "data": "this bundle's verified experience and generated practice tasks (not included)"},
            ext={"soma_sleep": {"sources": dataset["sources"], "train_rows": dataset["train_rows"],
                                "iters": train_info["iters"]}},
            parents=parents, default_layers=cfg.train["num_layers"])

    # ---- phase 5: gate

    def _cache_config_key(self) -> str:
        payload = {
            "base_path": self.cfg.base_path,
            "evals_dir": str(self.ev.dir),
            "serve": self.cfg.serve,
            "gate": self.cfg.gate,
            "version": _VERSION,
        }
        return sc.hash_bytes(sc.canonical_json(payload))[7:23]

    def evaluate(self, night: Path, tag: str, adapter: Path | None) -> dict:
        """Run the held-out suite against a freshly started server and return its eval report."""
        g = self.cfg.gate
        suite_dir, _ = self.gate_suite()
        tmpl = (f"{shlex.quote(sys.executable)} {shlex.quote(str(self.ev.cli))} run --split hidden --hidden-detail --suite-dir {shlex.quote(str(suite_dir))} "
                f"--endpoint {{endpoint}} --model {{model}} --seed {{seed}} --out {{out}} --max-tokens {int(g['max_tokens'])} "
                f"--jobs {int(g['jobs'])} --sandbox {shlex.quote(str(g['sandbox']))} --transcripts {shlex.quote(str(night / ('transcripts-' + tag)))}")
        with Server(self.cfg, adapter=adapter, log_path=night / f"server-{tag}.log") as srv:
            rep = CommandVerifier(tmpl, timeout_s=g["timeout_s"]).run(endpoint=srv.url, model=srv.model, seed=int(g["seed"]))
        atomic_write(night / f"report-{tag}.json", json.dumps(rep, indent=2) + "\n")
        return rep

    def baseline(self, night: Path) -> dict:
        """The bare base on the held-out suite. Measured once per base, suite, and eval config."""
        _, tasks = self.gate_suite()
        key = (
            f"{self.ev.task.suite_digest(tasks)[-16:]}-"
            f"{self.bundle.active()['spine']['hash'][-16:]}-{self._cache_config_key()}"
        )
        p = self.root / "baselines" / f"{key}.json"
        if p.is_file():
            return sc.load(p, "eval_report")
        rep = self.evaluate(night, "baseline", None)
        p.parent.mkdir(exist_ok=True)
        atomic_write(p, json.dumps(rep, indent=2) + "\n")
        return rep

    def incumbent_report(self, night: Path, suite_hash: str) -> dict | None:
        """How the craft we would replace scores on the same suite (from its own promotion, or measured now)."""
        inc = self.incumbent()
        if not inc:
            return None
        p = self.root / "incumbent.json"
        cache_key = sc.hash_bytes(sc.canonical_json({
            "craft": inc["hash"],
            "suite": suite_hash,
            "config": self._cache_config_key(),
        }))[7:23]
        if p.is_file():
            try:
                rec = json.loads(p.read_text())
            except json.JSONDecodeError:
                rec = None
            if (
                rec
                and rec.get("cache_key") == cache_key
                and rec.get("craft") == inc["hash"]
                and rec.get("report", {}).get("suite", {}).get("hash") == suite_hash
            ):
                return rec["report"]
        rep = self.evaluate(night, "incumbent", self.incumbent_adapter())
        atomic_write(p, json.dumps({"craft": inc["hash"], "cache_key": cache_key, "report": rep}, indent=2) + "\n")
        return rep

    # ---- the whole night

    def run(self, *, stop_after: str | None = None) -> dict:
        if stop_after and stop_after not in PHASES:
            raise SleepError(f"--stop-after must be one of {', '.join(PHASES)}")
        with file_lock(self.root / ".lock"):
            return self._run(stop_after)

    def _run(self, stop_after: str | None) -> dict:
        cfg, say = self.cfg, self.say
        state = self.state()
        tick = now()
        while now() == tick:  # log times are whole seconds: start on a fresh one so the window's edge is exact
            time.sleep(0.05)
        started = now()
        night_id = started.replace("-", "").replace(":", "")
        night = self.root / "nights" / night_id
        night.mkdir(parents=True)
        epoch0 = self.bundle.active()["epoch"]
        report = {"schema": "soma.sleep_report/0.1", "night": night_id, "started_at": started, "epoch_before": epoch0,
                  "outcome": "incomplete", "dir": str(night)}

        def done(outcome: str, why: str = "", *, advance: bool = True) -> dict:
            report.update(outcome=outcome, finished_at=now(), epoch_after=self.bundle.active()["epoch"])
            if why:
                report["why"] = why
            atomic_write(night / "report.json", json.dumps(report, indent=2) + "\n")
            if advance:
                atomic_write(self.root / "state.json",
                             json.dumps({"nights": state["nights"] + 1, "last_ts": started, "last_night": night_id}) + "\n")
            self.soma().log.append("note", {"what": "sleep", "night": night_id, "outcome": outcome, "why": why},
                                   epoch=report["epoch_after"])
            say(f"sleep: {outcome}" + (f" ({why})" if why else ""))
            return report

        hold = self.holdout()
        mined = self.mine(state["last_ts"], hold, started)
        report["mined"] = {"wins": len(mined["wins"]), "failures": {c: len(v) for c, v in sorted(mined["failures"].items())},
                           "skipped_held_out": mined["skipped"]["held_out"], "since": state["last_ts"] or None}
        say(f"mined {len(mined['wins'])} verified wins and {sum(len(v) for v in mined['failures'].values())} failures "
            f"since {state['last_ts'] or 'the beginning'}")
        if stop_after == "mine":
            return done("stopped", "after mine", advance=False)

        tasks, no_gen = self.plan_practice(night, mined["failures"], hold, night_id)
        say(f"practice plan: {len(tasks)} fresh tasks for {sorted({c for c, _ in tasks})}")
        if tasks and int(cfg.practice["attempts"]) > 0:
            with Server(cfg, adapter=self.incumbent_adapter(), log_path=night / "server-practice.log") as srv:
                runner = TaskRunner(self.soma(srv.router()), self.ev, max_tokens=int(cfg.practice["max_tokens"]),
                                    sandbox=cfg.practice["sandbox"], session=f"sleep-{night_id}")
                rows, tally = self.practice(runner, tasks)
        else:
            rows, tally = self.practice(None, tasks)
        report["practice"] = {"by_category": tally, "failures_without_generator": no_gen}
        if stop_after == "practice":
            return done("stopped", "after practice", advance=False)

        ds = self.build_dataset(night, mined["wins"] + rows, night_id)
        fresh = ds.pop("fresh")
        report["dataset"] = ds
        say(f"dataset: {ds['new_rows']} new rows {ds['sources']}, {ds['replay_rows']} replayed")
        if ds["new_rows"] < cfg.min_rows:
            return done("skipped", f"only {ds['new_rows']} new verified rows; need {cfg.min_rows}", advance=False)
        if ds["valid_rows"] == 0 or ds["train_rows"] == 0:
            return done(
                "skipped",
                "not enough new verified rows to form disjoint train and validation splits",
                advance=False,
            )
        if stop_after == "dataset":
            return done("stopped", "after dataset", advance=False)

        adapter, tinfo = self.train(night, ds["train_rows"])
        report["train"] = tinfo
        say(f"trained {tinfo['iters']} iterations in {tinfo['seconds']} s")
        craft = self.package(night, adapter, f"0.{state['nights'] + 1}.0", ds, tinfo)
        if stop_after == "train":
            return done("stopped", "after train", advance=False)

        g = cfg.gate
        metric = g["metric"]
        base_rep = self.baseline(night)
        inc_rep = self.incumbent_report(night, base_rep["suite"]["hash"])
        cand_rep = self.evaluate(night, "candidate", craft / "adapters")
        _, gate_tasks = self.gate_suite()
        cats = {t.id: category({"family": t.source.get("family"), "kind": t.kind}) for t in gate_tasks}
        report["gate"] = {
            "suite": cand_rep["suite"], "metric": metric,
            "baseline": base_rep["metrics"], "candidate": cand_rep["metrics"],
            "by_category": {"baseline": _by_category(base_rep, cats), "candidate": _by_category(cand_rep, cats)},
        }
        if inc_rep:
            report["gate"]["incumbent"] = inc_rep["metrics"]
            report["gate"]["by_category"]["incumbent"] = _by_category(inc_rep, cats)
        say(f"gate {metric}: base {base_rep['metrics'][metric]:.3f}"
            + (f", current {inc_rep['metrics'][metric]:.3f}" if inc_rep else "")
            + f", candidate {cand_rep['metrics'][metric]:.3f}")
        if stop_after == "gate":
            return done("stopped", "after gate", advance=False)

        if inc_rep and cand_rep["metrics"][metric] + 1e-12 < inc_rep["metrics"][metric] + float(g["min_delta"]):
            why = (f"{metric} {cand_rep['metrics'][metric]:.4f} does not beat the current epoch's "
                   f"{inc_rep['metrics'][metric]:.4f} by {g['min_delta']}")
            self.soma().log.append("flip", {"action": "rejected", "craft": cfg.craft_name, "reasons": [why]}, epoch=epoch0)
            return done("discarded", why, advance=False)
        if inc_rep:
            inc_regressions = []
            eps = 1e-12
            for name, inc_val in sorted(inc_rep["metrics"].items()):
                if name == metric:
                    continue
                if name not in cand_rep["metrics"]:
                    inc_regressions.append(f"{name}: missing from candidate")
                    continue
                drop = float(inc_val) - float(cand_rep["metrics"][name])
                if drop > float(g["max_regression"]) + eps:
                    inc_regressions.append(
                        f"{name}: dropped {drop:.4f} vs incumbent, limit {g['max_regression']}"
                    )
            if inc_regressions:
                why = "candidate regressed against the current epoch's craft: " + "; ".join(inc_regressions)
                self.soma().log.append("flip", {"action": "rejected", "craft": cfg.craft_name, "reasons": [why]}, epoch=epoch0)
                return done("discarded", why, advance=False)
        res = self.soma().try_promote(craft, _Replay(cand_rep), baseline_endpoint="", candidate_endpoint="",
                                      baseline_report=base_rep, primary_metric=metric, min_delta=float(g["min_delta"]),
                                      max_regression=float(g["max_regression"]), verifier_id="soma-sleep", seed=int(g["seed"]))
        report["receipt"] = {"hash": sc.content_hash(res.receipt), "passed": res.promoted}
        if not res.promoted:
            return done("discarded", "; ".join(res.reasons), advance=False)
        # Only a promoted night mutates live pool, critic, and cursor state.
        for r in fresh:
            append_jsonl(self.root / "pool.jsonl", r)
        critic_metrics = calibrate_critic_from_experience(self.bundle.root, fresh, holdout=hold)
        if critic_metrics["n_samples"] > 0:
            report["critic"] = critic_metrics
        ref = self.incumbent()
        inc_key = sc.hash_bytes(sc.canonical_json({
            "craft": ref["hash"],
            "suite": cand_rep["suite"]["hash"],
            "config": self._cache_config_key(),
        }))[7:23]
        atomic_write(
            self.root / "incumbent.json",
            json.dumps({"craft": ref["hash"], "cache_key": inc_key, "report": cand_rep}, indent=2) + "\n",
        )
        return done("promoted", f"{metric} {base_rep['metrics'][metric]:.3f} -> {cand_rep['metrics'][metric]:.3f}, "
                                f"now at epoch {res.epoch['epoch']}")


def _row_passed(row: dict) -> bool:
    if "passed" in row and row["passed"] is not None:
        return bool(row["passed"])
    source = str(row.get("source") or "")
    return source in ("win", "self", "reference")


def _row_prompt_text(row: dict) -> str:
    if "prompt" in row:
        return str(row.get("prompt") or "")
    if "messages" in row:
        msgs = row.get("messages") or []
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content") or "")
    return ""


def _row_in_holdout(row: dict, hold: dict | None) -> bool:
    if not hold:
        return False
    task_id = row.get("task")
    if task_id and task_id in hold.get("ids", set()):
        return True
    digest = row.get("digest")
    if digest and digest in hold.get("digests", set()):
        return True
    norm = _normalize_prompt(_row_prompt_text(row))
    return bool(norm and _prompt_matches_holdout(norm, hold.get("prompts", ())))


def calibrate_critic_from_experience(
    bundle_root: str | Path,
    rows: list[dict],
    *,
    epochs: int = 15,
    holdout: dict | None = None,
) -> dict:
    """Load (or create) the bundle's WorldModelCritic, calibrate on mined rows + surprise replay, and save."""
    root = Path(bundle_root)
    world_dir = root / "world_model"
    critic = (
        WorldModelCritic.load(world_dir)
        if (world_dir / "critic.npz").is_file() and (world_dir / "world.toml").is_file()
        else WorldModelCritic()
    )
    hold = holdout
    if hold is None and (root / "sleep.toml").is_file():
        try:
            hold = Sleep(root, say=lambda *_: None).holdout()
        except Exception:
            hold = None

    examples: list[dict] = []
    for r in rows or ():
        if _row_in_holdout(r, hold):
            continue
        if "prompt" in r and ("response" in r or "candidate" in r):
            examples.append({
                "prompt": str(r.get("prompt") or ""),
                "candidate": str(r.get("candidate") if "candidate" in r else (r.get("response") or "")),
                "passed": _row_passed(r),
                "failure_mode": str(r.get("failure_mode") or ""),
                "handbook_hits": int(r.get("handbook_hits", 0) or 0),
            })
        elif "messages" in r:
            msgs = r["messages"]
            user_msg = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
            asst_msg = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "assistant"), "")
            if user_msg or asst_msg:
                examples.append({
                    "prompt": str(user_msg),
                    "candidate": str(asst_msg),
                    "passed": _row_passed(r),
                    "failure_mode": str(r.get("failure_mode") or ""),
                })

    replay_path = root / "plasticity" / "surprise_replay.jsonl"
    if replay_path.is_file():
        for ep in read_jsonl(replay_path):
            if _row_in_holdout(ep, hold):
                continue
            examples.append({
                "prompt": str(ep.get("prompt") or ""),
                "candidate": str(ep.get("response") or ""),
                "passed": bool(ep.get("passed", False)),
                "failure_mode": str(ep.get("failure_mode") or ""),
            })

    if not examples:
        return {"loss_before": 0.0, "loss_after": 0.0, "accuracy": 0.0, "n_samples": 0}

    metrics = critic.calibrate(examples, epochs=epochs)
    critic.save(world_dir)
    return metrics


def curiosity_order_failures(
    bundle_root: str | Path,
    fail_counts: dict[str, int],
    *,
    holdout: dict | None = None,
    since_ts: str | None = None,
    window_days: int = 7,
) -> list[tuple[str, int]]:
    """Blend failure counts with bounded, recent surprise priorities so blind spots go first."""
    if not fail_counts:
        return []
    root = Path(bundle_root)
    since = since_ts
    if since is None:
        since = (datetime.now(timezone.utc) - timedelta(days=max(1, int(window_days)))).strftime("%Y-%m-%dT%H:%M:%SZ")
    totals: dict[str, float] = {}
    replay_path = root / "plasticity" / "surprise_replay.jsonl"
    if replay_path.is_file():
        for rec in read_jsonl(replay_path):
            if since and str(rec.get("ts") or "") < since:
                continue
            if _row_in_holdout(rec, holdout):
                continue
            try:
                surprise = float(rec.get("surprise", 0.0))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(surprise):
                continue
            cat = str(rec.get("category") or "uncategorized").strip().lower()
            totals[cat] = min(10.0, totals.get(cat, 0.0) + min(1.0, max(0.0, surprise)))

    def _score(item: tuple[str, int]) -> tuple[float, float, str]:
        cat, cnt = item
        pri = totals.get(str(cat).strip().lower(), 0.0)
        return (-(float(cnt) + 2.0 * pri), -float(cnt), str(cat))

    ranked = sorted(fail_counts.items(), key=_score)
    return [(cat, int(cnt)) for cat, cnt in ranked]


# ---------------------------------------------------------------- trainer and craft packaging (shared with `soma learn`)

def run_trainer(t: dict, base_path: str, work: Path, n_train: int, *, resume_adapter: Path | None = None) -> tuple[Path, dict]:
    """Run the `[train]` command on `work/data` and return (adapter directory, info). Writes `work/lora.yaml`
    and `work/train.log`."""
    iters = max(int(t["min_iters"]), min(int(t["max_iters"]), int(t["epochs"]) * n_train // max(1, int(t["batch_size"]))))
    out = work / "adapter"
    inc = resume_adapter
    resume_tokens = (
        [tok.format(adapter=str(inc)) for tok in shlex.split(t["resume_args"])]
        if inc and t["resume_args"]
        else []
    )
    resume = " ".join(shlex.quote(tok) for tok in resume_tokens)
    lora_config = work / "lora.yaml"  # JSON is YAML; mlx_lm lora -c reads it
    atomic_write(lora_config, json.dumps({"lora_parameters": {"keys": list(t["lora_keys"]), "rank": int(t["lora_rank"]),
                                                              "scale": float(t["lora_scale"]), "dropout": float(t["lora_dropout"])}}) + "\n")
    fill = {**{k: v for k, v in t.items() if k not in ("command", "resume_args", "resume")},
            "base": base_path, "data": str(work / "data"), "out": str(out), "iters": iters, "resume": resume,
            "lora_config": str(lora_config)}
    argv = []
    for a in shlex.split(t["command"]):
        if a == "{resume}":
            argv += resume_tokens
        else:
            argv.append(a.format(**fill))
    t0 = time.monotonic()
    with open(work / "train.log", "ab") as log:
        try:
            p = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=t["timeout_s"])
        except (OSError, subprocess.TimeoutExpired) as e:
            raise SleepError(f"training did not complete: {e}") from e
    if p.returncode != 0:
        raise SleepError(f"the trainer exited with code {p.returncode}; see {work / 'train.log'}")
    if not (out / "adapters.safetensors").is_file() or not (out / "adapter_config.json").is_file():
        raise SleepError("the trainer wrote no adapters.safetensors and adapter_config.json")
    return out, {"iters": iters, "seconds": round(time.monotonic() - t0, 1), "resumed_from": str(inc) if inc else None}


def package_lora_craft(out: Path, adapter: Path, *, name: str, version: str, description: str, license: str, base: dict,
                       router: dict, provenance: dict, ext: dict, parents: list | None = None,
                       default_layers: int = 8) -> Path:
    """Wrap an mlx-lm adapter directory as a verified `soma.craft/0.2` pinned to `base`."""
    shutil.rmtree(out, ignore_errors=True)
    (out / "adapters").mkdir(parents=True)
    for f in ("adapters.safetensors", "adapter_config.json"):
        shutil.copy(adapter / f, out / "adapters" / f)
    ac = json.loads((adapter / "adapter_config.json").read_text())
    lp = ac.get("lora_parameters", {})
    rank = int(lp.get("rank", 8))
    targets = lora_targets(lp)
    roles = {"adapters/adapters.safetensors": "weights", "adapters/adapter_config.json": "config"}
    doc = {
        "schema": "soma.craft/0.2", "name": name, "version": version, "kind": "lora",
        "description": description,
        "license": license, "created_at": now(), "base": base,
        "adapter": {"format": "mlx-lora", "rank": rank, "alpha": float(lp.get("scale", 1.0)) * rank,
                    "target_modules": targets,
                    "layers": f"last {ac.get('num_layers', default_layers)}", "fused": False},
        "files": [dict(f, role=roles.get(f["path"], "doc")) for f in sc.build_craft_files(out)],
        "router": router,
        "provenance": dict(provenance),
        "ext": ext,
    }
    if parents:
        doc["provenance"]["parents"] = parents
    try:
        sc.validate(doc, "craft")
    except sc.ContractError:
        doc["adapter"].pop("layers", None)
        sc.validate(doc, "craft")
    (out / "craft.toml").write_text(tomli_w.dumps(doc))
    sc.verify_craft_dir(out, base_hash=base["hash"])
    return out


def _row(messages: list, *, source: str, category: str, task: str | None = None, turn: str | None = None,
         passed: bool = True, failure_mode: str = "") -> dict:
    row = {
        "id": sc.hash_bytes(sc.canonical_json(messages))[7:31],
        "source": source,
        "category": category,
        "messages": messages,
        "passed": bool(passed),
        "failure_mode": failure_mode,
    }
    if task:
        row["task"] = task
    if turn:
        row["turn"] = turn
    return row


def _by_category(rep: dict, cats: dict) -> dict:
    out = {}
    for t in rep.get("tasks", []):
        c = out.setdefault(cats.get(t["id"], "other"), [0, 0])
        c[0] += int(t["score"] >= 1.0)
        c[1] += 1
    return {c: {"passed": p, "total": n} for c, (p, n) in sorted(out.items())}


__all__ = [
    "Sleep", "SleepConfig", "SleepError", "Server", "PracticeError",
    "write_default_config", "run_trainer", "package_lora_craft",
    "calibrate_critic_from_experience", "curiosity_order_failures",
]

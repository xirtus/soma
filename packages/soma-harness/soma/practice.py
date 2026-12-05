# SPDX-License-Identifier: GPL-3.0-or-later
"""Verified work and practice on eval-format tasks.

A task is a directory in the eval suite's format (task.toml, prompt.md, workspace/, hidden/). The model
answers it through the bundle's endpoints, a compiler and hidden tests decide, and both the turn and the
verdict land in the experience log with the task's family and seed. That tag is what lets the nightly
loop (sleep.py) turn a failure into fresh practice tasks of the same kind.

The eval suite is not a dependency of this package. It is imported from the directory named in
sleep.toml (`evals_dir`), so the task format, the prompt and the verifiers stay owned by `evals/`.
"""
from __future__ import annotations

import hashlib
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from .models import ModelError, text_of


class PracticeError(RuntimeError):
    pass


def load_evals(evals_dir: str | Path) -> SimpleNamespace:
    """Import soma_evals from `evals_dir` (the repo's evals/ directory)."""
    d = Path(evals_dir).expanduser().resolve()
    if not (d / "soma_evals" / "__init__.py").is_file():
        raise PracticeError(f"{d} does not hold the eval suite (no soma_evals/ package)")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    names = ("build", "families", "patch", "prompt", "task", "verify")
    mods = {n: importlib.import_module(f"soma_evals.{n}") for n in names}
    return SimpleNamespace(dir=d, cli=d / "soma-eval", **mods)


def task_tag(task) -> dict:
    """What the experience log keeps about a task: enough to group failures and to never train on a gate task."""
    src = task.source or {}
    tag = {"id": task.id, "kind": task.kind, "digest": task.digest(), "domains": list(task.domains)}
    if src.get("origin") == "generator":
        tag.update(family=src.get("family"), seed=str(src.get("seed")))
    return tag


def category(tag: dict) -> str:
    """Failures are grouped by generator family when there is one, by task kind otherwise."""
    return tag.get("family") or tag.get("kind") or "unknown"


def reference_reply(ev, task) -> str | None:
    """The task's reference solution, written in the reply form the eval prompt asks for."""
    files = ev.verify.solution_files(task)
    if not files or set(files) != set(task.editable):
        return None
    return "\n\n".join(f"```rust path={rel}\n{body.rstrip()}\n```" for rel, body in sorted(files.items()))


def derive_seed(*parts) -> int:
    h = hashlib.blake2b(":".join(str(p) for p in parts).encode(), digest_size=8).digest()
    return int.from_bytes(h, "big")


@dataclass
class Attempt:
    task_id: str
    passed: bool
    failure: str | None
    reply: str
    turn_id: str
    messages: list


class TaskRunner:
    """Answer eval-format tasks through a Soma's endpoints and log verified outcomes."""

    def __init__(self, soma, ev, *, role: str = "code", max_tokens: int = 1024, sandbox: str = "auto", session: str = ""):
        self.soma, self.ev, self.role, self.max_tokens, self.session = soma, ev, role, max_tokens, session
        self.sandbox = ev.verify.sandbox(sandbox)

    def attempt(self, task, *, origin: str = "work", temperature: float = 0.0, seed: int = 0) -> Attempt:
        ev = self.ev
        messages = ev.prompt.build_messages(task)
        _, resp = self.soma.models.chat(messages, role=self.role, temperature=temperature, seed=seed,
                                        max_tokens=self.max_tokens, stream=False)
        reply = text_of(resp)
        files = {rel: (task.workspace / rel).read_text() for rel in task.editable}
        try:
            v = ev.verify.verify(task, ev.patch.parse_reply(reply, files), sandbox_cmd=self.sandbox["cmd"])
            passed, failure, detail = v["pass"], v["failure"], v["log"][-600:]
        except ev.patch.PatchError as e:
            passed, failure, detail = False, e.kind, str(e)
        epoch = self.soma.epoch
        mounted = [c["hash"] for c in epoch.get("crafts", [])]
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next(m["content"] for m in messages if m["role"] == "user")
        turn_id = self.soma.log.append(
            "turn", {"prompt": user, "system": system, "response": reply, "role": self.role, "origin": origin,
                     "task": task_tag(task), "sampling": {"temperature": temperature, "seed": seed}},
            session=self.session, epoch=epoch["epoch"], crafts=mounted)
        self.soma.log.append("verdict", {"passed": bool(passed), "verifier": f"soma-evals:{task.verify['type']}",
                                         "failure": failure, "detail": "" if passed else detail},
                             session=self.session, epoch=epoch["epoch"], ref=turn_id)
        return Attempt(task.id, bool(passed), failure, reply, turn_id, messages)

    def work(self, tasks, *, origin: str = "work", progress=None) -> list[Attempt]:
        out = []
        for t in tasks:
            try:
                a = self.attempt(t, origin=origin)
            except ModelError as e:
                raise PracticeError(f"no answer from the model for {t.id}: {e}") from e
            out.append(a)
            if progress:
                progress(a)
        return out

# SPDX-License-Identifier: GPL-3.0-or-later
"""The thin control loop: route a prompt to crafts, memory and a model; log it; gate upgrades."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import soma_contract as sc

from .bundle import Bundle, BundleError
from .crafts import CraftRouter, MountedCraft, load_crafts
from .experience import ExperienceLog
from .handbook import Handbook, load_handbooks
from .models import ModelRouter, text_of
from .skills import SkillStore
from .util import atomic_write
from .verify import Verifier, run_gate

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")


@dataclass
class Reply:
    text: str
    turn_id: str
    epoch: int
    crafts: list[str]
    adapter: str | None
    endpoint: str
    skills: list[str]


@dataclass
class PromotionResult:
    promoted: bool
    receipt: dict
    epoch: dict | None
    reasons: list[str]


class Soma:
    def __init__(self, bundle: Bundle | str | Path, models: ModelRouter | None = None):
        self.bundle = bundle if isinstance(bundle, Bundle) else Bundle(bundle)
        self.models = models or ModelRouter.from_file(self.bundle.root / "models.toml")
        self.log = ExperienceLog(self.bundle.root / "experience")
        self.skills = SkillStore(self.bundle.root / "skills")
        self._hash = None
        self.reload()

    # ------------------------------------------------------------ state

    def reload(self) -> bool:
        """Pick up a new active epoch if the manifest moved. Returns True when it did."""
        m = self.bundle.manifest()
        if m["active_epoch_hash"] == self._hash:
            return False
        self.epoch = self.bundle.active()
        self.crafts: list[MountedCraft] = load_crafts(self.bundle, self.epoch)
        self.handbooks: list[Handbook] = load_handbooks(self.bundle, self.epoch)
        self.router = CraftRouter(self.crafts)
        self._hash = m["active_epoch_hash"]
        return True

    def identity(self) -> str:
        p = self.bundle.root / "identity" / "SOUL.md"
        return p.read_text("utf-8").strip() if p.is_file() else ""

    # ------------------------------------------------------------ answering

    def build_system_prompt(self, prompt: str) -> tuple[str, list[str]]:
        parts = [self.identity()] if self.identity() else []
        used = []
        for s in self.skills.search(prompt):
            parts.append(f"## Skill: {s.name}\n{s.body}")
            used.append(s.name)
        facts, seen = [], set()
        for term in dict.fromkeys(_IDENT.findall(prompt)):
            for hb in self.handbooks:
                for key, val in hb.search(term, limit=2):
                    if (hb.name, key) not in seen and len(facts) < 8:
                        seen.add((hb.name, key))
                        facts.append(f"- {hb.name}:{key} = {val}")
        if facts:
            parts.append("## Reference facts (exact, from handbooks; trust these over memory)\n" + "\n".join(facts))
        return "\n\n".join(parts), used

    def respond(self, prompt: str, *, session: str = "", role: str = "chat", domains: list[str] = (),
                history: list[dict] = (), **params) -> Reply:
        self.reload()
        picked = self.router.select(prompt, domains)
        # One LoRA per request in v0.1: the best-ranked one. Stacking adapters needs server support.
        lora = next((c for c in picked if c.kind == "lora"), None)
        system, used_skills = self.build_system_prompt(prompt)
        messages = ([{"role": "system", "content": system}] if system else []) + list(history) + [{"role": "user", "content": prompt}]
        adapter = str(lora.adapter_dir) if lora and self.models.candidates(role, needs_adapter=True) else None
        endpoint, resp = self.models.chat(messages, role=role, adapter_path=adapter, craft_hash=lora.hash if adapter else None, **params)
        text = text_of(resp)
        mounted = [lora.hash] if adapter else []
        turn_id = self.log.append(
            "turn",
            {"prompt": prompt, "response": text, "role": role, "endpoint": endpoint.name, "model": endpoint.model,
             "skills": used_skills, "routed": [c.name for c in picked], "usage": resp.get("usage", {})},
            session=session, epoch=self.epoch["epoch"], crafts=mounted,
        )
        for s in used_skills:
            self.skills.record_use(s, session=session)
        return Reply(text, turn_id, self.epoch["epoch"], mounted, adapter, endpoint.name, used_skills)

    def record_verdict(self, turn_id: str, passed: bool, *, verifier: str = "", detail: str = "", session: str = "") -> str:
        """Attach a deterministic outcome (compile, tests, ...) to a turn. This is what training later learns from."""
        return self.log.append("verdict", {"passed": bool(passed), "verifier": verifier, "detail": detail},
                               session=session, epoch=self.epoch["epoch"], ref=turn_id)

    # ------------------------------------------------------------ upgrades

    def try_promote(self, craft_src: str | Path, verifier: Verifier, *, baseline_endpoint: str,
                    candidate_endpoint: str | Callable[[Path], str], model: str = "default",
                    primary_metric: str = "pass_rate", min_delta: float = 0.01, max_regression: float = 0.0,
                    verifier_id: str = "local", seed: int = 0, baseline_report: dict | None = None,
                    mount: str = "on_demand") -> PromotionResult:
        """Stage a craft, gate it against the bare base, and flip to a new epoch only if the gate passes.

        `candidate_endpoint` is a URL already serving base + this craft, or a function that takes the
        staged craft directory and returns such a URL. A failed gate deletes the staged copy; the live
        epoch is untouched either way until the final atomic flip.
        """
        doc, staged = self.bundle.stage_craft(craft_src)
        chash = sc.content_hash(doc)
        try:
            cand_url = candidate_endpoint(staged) if callable(candidate_endpoint) else candidate_endpoint
            receipt, b, c = run_gate(
                verifier, subject={"kind": "craft", "name": doc["name"], "version": doc["version"], "hash": chash},
                base=self.bundle.active()["spine"], baseline_endpoint=baseline_endpoint, candidate_endpoint=cand_url,
                model=model, primary_metric=primary_metric, min_delta=min_delta, max_regression=max_regression,
                verifier_id=verifier_id, seed=seed, baseline_report=baseline_report,
            )
        except BaseException:
            self.bundle.discard_staged(staged)
            raise
        rdir = self.bundle.root / "staging" / "reports"
        rdir.mkdir(exist_ok=True)
        for tag, rep in (("baseline", b), ("candidate", c)):
            atomic_write(rdir / f"{doc['name']}@{doc['version']}.{tag}.json", json.dumps(rep, indent=2) + "\n")
        if not receipt["gate"]["passed"]:
            self.bundle.discard_staged(staged)
            self.log.append("flip", {"action": "rejected", "craft": doc["name"], "version": doc["version"],
                                     "reasons": receipt["gate"].get("reasons", [])}, epoch=self.epoch["epoch"])
            return PromotionResult(False, receipt, None, receipt["gate"].get("reasons", []))
        cand = self.bundle.propose(
            add_crafts=[{"name": doc["name"], "version": doc["version"], "hash": chash, "mount": mount}],
            reason=f"craft {doc['name']} {doc['version']}: {primary_metric} "
                   f"{b['metrics'][primary_metric]:.4f} -> {c['metrics'][primary_metric]:.4f}",
        )
        try:
            new = self.bundle.promote(cand, receipts=[receipt], staged_crafts=[staged], scores=c["metrics"])
        except (BundleError, sc.ContractError):
            self.bundle.discard_staged(staged)
            raise
        self.log.append("flip", {"action": "promoted", "craft": doc["name"], "version": doc["version"], "to": new["epoch"]},
                        epoch=new["epoch"])
        self.reload()
        return PromotionResult(True, receipt, new, [])

    def rollback(self, to: int | None = None, reason: str = "") -> dict:
        target = self.bundle.rollback(to, reason)
        self.log.append("flip", {"action": "rollback", "to": target["epoch"], "reason": reason}, epoch=target["epoch"])
        self.reload()
        return target

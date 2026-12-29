# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 8: Autonomous Homeostatic Curiosity Daemon (``soma daemon``).

When Soma is idle, :class:`HomeostaticDaemon` monitors epistemic tension in the
Tier 3 :class:`~soma.plasticity.RelationalGraph` and open curiosity priorities in
``surprise_replay.jsonl``. If tension exceeds :attr:`HeartbeatPolicy.tension_threshold`,
the daemon wakes within its cycle and wall-clock budgets, synthesizes and verifies
sandboxed frontier probes (via an injectable ``probe_fn`` or the built-in
:class:`~egm.co_decode.DualLoopVerifierSynthesizer`), resolves verified nodes in the
relational graph, records verified breakthroughs to ``plasticity/`` and ``experience/``,
and returns to rest once homeostasis is restored.
"""
from __future__ import annotations

import json
import math
import re
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .orchestrator import Soma
from .util import append_jsonl, atomic_write, now

DEFAULT_ALLOWED_DOMAINS: tuple[str, ...] = ("struct-layout", "mmio", "protocol")

_TOML_FENCE_RE = re.compile(r"```(?:toml)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_KV_LINE_RE = re.compile(r"^\s*(?:[-*]\s*)?([A-Za-z_][A-Za-z0-9_-]*)\s*[:=]\s*(.+?)\s*$")


def _parse_bool(raw: Any, default: bool | None = None) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return bool(raw)
    text = str(raw).strip().lower()
    if text in ("true", "yes", "on", "1"):
        return True
    if text in ("false", "no", "off", "0"):
        return False
    if default is not None:
        return default
    raise ValueError(f"invalid boolean policy value: {raw!r}")


def _parse_str_list(raw: Any, default: list[str]) -> list[str]:
    if isinstance(raw, (list, tuple)):
        return [str(x).strip().strip("\"'") for x in raw if str(x).strip()]
    if raw is None:
        return list(default)
    text = str(raw).strip()
    if not text:
        return list(default)
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if not text.strip():
        return []
    return [part.strip().strip("\"'") for part in text.split(",") if part.strip().strip("\"'")]


@dataclass
class HeartbeatPolicy:
    """Budget and safety bounds parsed from ``<bundle>/identity/HEARTBEAT.md``."""

    max_cycles: int = 5
    max_wall_s: float = 30.0
    tension_threshold: float = 0.25
    tasks_per_cycle: int = 8
    sandbox_only: bool = True
    allowed_domains: list[str] = field(default_factory=lambda: list(DEFAULT_ALLOWED_DOMAINS))

    @classmethod
    def from_file(cls, path: str | Path) -> HeartbeatPolicy:
        """Parse ``HEARTBEAT.md`` (fenced TOML block or ``key: value`` lines).

        Returns safe defaults if the file is missing or contains no policy keys.
        """
        p = Path(path)
        defaults = cls()
        if not p.is_file():
            return defaults

        text = p.read_text("utf-8")
        raw: dict[str, Any] = {}

        # 1. Prefer fenced ```toml ... ``` blocks if present; malformed policy fails closed.
        for match in _TOML_FENCE_RE.finditer(text):
            block = match.group(1)
            try:
                parsed = tomllib.loads(block)
            except tomllib.TOMLDecodeError as e:
                raise ValueError(f"{p}: malformed HEARTBEAT.md TOML policy block: {e}") from e
            if isinstance(parsed, dict):
                for section in ("heartbeat", "policy", "daemon"):
                    if isinstance(parsed.get(section), dict):
                        raw.update(parsed[section])
                for k, v in parsed.items():
                    if not isinstance(v, dict):
                        raw[k] = v

        # 2. Also parse plain key: value / key = value lines outside fenced blocks
        stripped_text = _TOML_FENCE_RE.sub("", text)
        known_keys = {
            "max_cycles",
            "max_wall_s",
            "tension_threshold",
            "tasks_per_cycle",
            "sandbox_only",
            "allowed_domains",
        }
        for line in stripped_text.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            m = _KV_LINE_RE.match(s)
            if not m:
                continue
            key = m.group(1).strip().lower().replace("-", "_")
            if key not in known_keys or key in raw:
                continue
            val = m.group(2).strip()
            # Strip inline comments unless inside quotes/brackets
            if " #" in val and not (val.startswith("[") or val.startswith('"') or val.startswith("'")):
                val = val.split(" #", 1)[0].strip()
            raw[key] = val

        def _int(key: str, default: int, minimum: int = 0) -> int:
            if key not in raw:
                return default
            if isinstance(raw[key], bool):
                raise ValueError(f"{p}: {key} must be an integer, got {raw[key]!r}")
            try:
                value = int(raw[key])
            except (TypeError, ValueError) as e:
                raise ValueError(f"{p}: {key} must be an integer, got {raw[key]!r}") from e
            if value < minimum:
                raise ValueError(f"{p}: {key} must be >= {minimum}, got {value!r}")
            return value

        def _float(key: str, default: float, minimum: float = 0.0) -> float:
            if key not in raw:
                return default
            try:
                value = float(raw[key])
            except (TypeError, ValueError) as e:
                raise ValueError(f"{p}: {key} must be a number, got {raw[key]!r}") from e
            if not math.isfinite(value) or value < minimum:
                raise ValueError(f"{p}: {key} must be finite and >= {minimum}, got {raw[key]!r}")
            return value

        if "allowed_domains" in raw:
            allowed_domains = _parse_str_list(raw["allowed_domains"], default=[])
        else:
            allowed_domains = list(defaults.allowed_domains)
        return cls(
            max_cycles=_int("max_cycles", defaults.max_cycles, minimum=0),
            max_wall_s=_float("max_wall_s", defaults.max_wall_s, minimum=0.01),
            tension_threshold=_float("tension_threshold", defaults.tension_threshold, minimum=0.0),
            tasks_per_cycle=_int("tasks_per_cycle", defaults.tasks_per_cycle, minimum=1),
            sandbox_only=(
                _parse_bool(raw["sandbox_only"])
                if "sandbox_only" in raw
                else defaults.sandbox_only
            ),
            allowed_domains=allowed_domains,
        )


# ------------------------------------------------ Built-in sandboxed domain specs


def _domain_spec(domain: str) -> dict[str, Any]:
    """Return a deterministic sandboxed relational domain spec for DualLoopVerifierSynthesizer."""
    key = domain.strip().lower()

    if key == "struct-layout":
        align_rank = {"u8": 1, "u16": 2, "u32": 4, "u64": 8, "packed_hdr": 1, "c_struct": 8}

        def _struct_rule(edges: Sequence[tuple[str, str, str]]) -> bool:
            for s, r, d in edges:
                a_s, a_d = align_rank.get(s, 1), align_rank.get(d, 1)
                if r == "fits_in":
                    if not (a_s <= a_d):
                        return False
                elif r == "pads_before":
                    if not (a_s < a_d):
                        return False
                elif r == "aligns_to":
                    if not (a_s == a_d):
                        return False
                else:
                    return False
            return True

        return {
            "domain": "struct-layout",
            "nodes": ["u8", "u16", "u32", "u64", "packed_hdr", "c_struct"],
            "rels": ["fits_in", "pads_before", "aligns_to"],
            "rule_fn": _struct_rule,
            "initial_observations": [
                ("u8", "fits_in", "u32", True),
                ("u64", "fits_in", "u8", False),
                ("u8", "pads_before", "u64", True),
                ("u64", "pads_before", "u16", False),
                ("u64", "aligns_to", "c_struct", True),
                ("u16", "aligns_to", "u64", False),
            ],
        }

    if key == "mmio":
        ro_regs = {"status_reg", "fifo_rx"}
        ctrl_regs = {"ctrl_reg", "irq_mask"}
        data_regs = {"dma_addr", "fifo_tx", "fifo_rx"}

        def _mmio_rule(edges: Sequence[tuple[str, str, str]]) -> bool:
            for s, r, d in edges:
                if s == d:
                    return False
                if r == "must_write_before":
                    if s in ro_regs or d in ro_regs:
                        return False
                elif r == "clears":
                    if not (s in ctrl_regs and d == "status_reg"):
                        return False
                elif r == "gates":
                    if not (s in ctrl_regs and d in data_regs):
                        return False
                else:
                    return False
            return True

        return {
            "domain": "mmio",
            "nodes": ["ctrl_reg", "status_reg", "dma_addr", "irq_mask", "fifo_tx", "fifo_rx"],
            "rels": ["must_write_before", "clears", "gates"],
            "rule_fn": _mmio_rule,
            "initial_observations": [
                ("dma_addr", "must_write_before", "ctrl_reg", True),
                ("status_reg", "must_write_before", "ctrl_reg", False),
                ("ctrl_reg", "clears", "status_reg", True),
                ("fifo_tx", "clears", "dma_addr", False),
                ("irq_mask", "gates", "dma_addr", True),
                ("fifo_rx", "gates", "ctrl_reg", False),
            ],
        }

    if key == "protocol":
        stage = {"SYN": 0, "SYN_ACK": 1, "ACK": 2, "DATA": 3, "FIN": 4, "RST": 5}

        def _proto_rule(edges: Sequence[tuple[str, str, str]]) -> bool:
            for s, r, d in edges:
                ps, pd = stage.get(s, -1), stage.get(d, -1)
                if ps < 0 or pd < 0:
                    return False
                if r == "precedes":
                    if not (ps < pd and s != "RST"):
                        return False
                elif r == "acks":
                    if not ((s == "SYN_ACK" and d == "SYN") or (s == "ACK" and d in ("SYN_ACK", "DATA", "FIN"))):
                        return False
                elif r == "terminates":
                    if not (s in ("FIN", "RST") and d in ("SYN", "SYN_ACK", "ACK", "DATA")):
                        return False
                else:
                    return False
            return True

        return {
            "domain": "protocol",
            "nodes": ["SYN", "SYN_ACK", "ACK", "DATA", "FIN", "RST"],
            "rels": ["precedes", "acks", "terminates"],
            "rule_fn": _proto_rule,
            "initial_observations": [
                ("SYN", "precedes", "SYN_ACK", True),
                ("FIN", "precedes", "SYN", False),
                ("ACK", "acks", "DATA", True),
                ("SYN", "acks", "FIN", False),
                ("RST", "terminates", "DATA", True),
                ("DATA", "terminates", "SYN", False),
            ],
        }

    # Generic deterministic DAG domain for custom allowed domains
    order = {"spec": 0, "draft": 1, "check": 2, "artifact": 3}

    def _generic_rule(edges: Sequence[tuple[str, str, str]]) -> bool:
        for s, r, d in edges:
            os_, od_ = order.get(s, -1), order.get(d, -1)
            if r == "precedes":
                if not (0 <= os_ < od_):
                    return False
            elif r == "verifies":
                if not (s == "check" and d in ("draft", "artifact")):
                    return False
            else:
                return False
        return True

    return {
        "domain": key or "generic",
        "nodes": ["spec", "draft", "check", "artifact"],
        "rels": ["precedes", "verifies"],
        "rule_fn": _generic_rule,
        "initial_observations": [
            ("spec", "precedes", "draft", True),
            ("artifact", "precedes", "spec", False),
            ("check", "verifies", "artifact", True),
            ("draft", "verifies", "spec", False),
        ],
    }


def _infer_node_domain(node: Mapping[str, Any], allowed_domains: Sequence[str]) -> str | None:
    """Resolve a relational graph node's target domain, respecting ``allowed_domains``.

    An empty allowlist denies every domain (it never means "allow all").
    """
    attrs = node.get("attrs") or {}
    explicit = attrs.get("domain") or attrs.get("category")
    allowed_set = {d.strip().lower() for d in allowed_domains if d.strip()}

    if explicit:
        dom = str(explicit).strip().lower()
        if dom not in allowed_set:
            return None
        return dom

    text = f"{node.get('kind', '')} {node.get('id', '')} {node.get('label', '')}".lower()
    inferred: str | None = None
    if any(tok in text for tok in ("struct", "layout", "align", "padding", "abi", "repr")):
        inferred = "struct-layout"
    elif any(tok in text for tok in ("mmio", "register", "irq", "dma", "csr", "reg")):
        inferred = "mmio"
    elif any(tok in text for tok in ("protocol", "frame", "packet", "handshake", "state", "syn", "ack")):
        inferred = "protocol"

    if inferred is not None:
        return inferred if inferred in allowed_set else None

    return allowed_domains[0].strip().lower() if allowed_set else None


class HomeostaticDaemon:
    """Autonomous idle-time curiosity loop driven by epistemic tension."""

    def __init__(
        self,
        soma: Soma,
        *,
        policy: HeartbeatPolicy | None = None,
        sandbox_runner: Callable[[Callable[[dict[str, Any]], Mapping[str, Any]], dict[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self.soma = soma
        if policy is None:
            hb_path = self.soma.bundle.root / "identity" / "HEARTBEAT.md"
            self.policy = HeartbeatPolicy.from_file(hb_path)
        else:
            self.policy = policy
        self.sandbox_runner = sandbox_runner
        self.heartbeat_log_path = self.soma.bundle.root / "plasticity" / "heartbeat_log.jsonl"
        self._state_path = self.soma.bundle.root / "plasticity" / "daemon_state.json"
        self._resolved_curiosity_categories: set[str] = self._load_resolved_categories()

    def _load_resolved_categories(self) -> set[str]:
        if not self._state_path.is_file():
            return set()
        try:
            raw = json.loads(self._state_path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(f"corrupt daemon state {self._state_path}: {e}") from e
        vals = raw.get("resolved_curiosity_categories", []) if isinstance(raw, dict) else []
        if not isinstance(vals, list):
            raise ValueError(f"{self._state_path}: resolved_curiosity_categories must be a list")
        return {str(v).strip().lower() for v in vals if str(v).strip()}

    def _save_resolved_categories(self) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(
            self._state_path,
            json.dumps(
                {"resolved_curiosity_categories": sorted(self._resolved_curiosity_categories)},
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )

    # ------------------------------------------------------------ tension scan

    def _open_curiosity_targets(self) -> list[tuple[str, float]]:
        """Return unresolved curiosity categories with non-daemon surprise mass above threshold."""
        allowed_set = {d.strip().lower() for d in self.policy.allowed_domains if d.strip()}
        priorities = self.soma.plasticity.curiosity_priorities()
        if not priorities:
            return []

        # Compute non-daemon surprise mass so daemon's own verified breakthroughs don't loop forever
        non_daemon_mass: dict[str, float] = {}
        for rec in self.soma.plasticity.read_surprise_replay():
            if rec.get("session") == "daemon":
                continue
            if rec.get("passed") and float(rec.get("surprise", 0.0)) < self.policy.tension_threshold:
                continue
            cat = str(rec.get("category") or "uncategorized").strip().lower()
            non_daemon_mass[cat] = non_daemon_mass.get(cat, 0.0) + float(rec.get("surprise", 0.0))

        open_targets: list[tuple[str, float]] = []
        for cat, _total in priorities:
            cat_l = cat.strip().lower()
            if cat_l in self._resolved_curiosity_categories:
                continue
            if cat_l not in allowed_set:
                continue
            mass = non_daemon_mass.get(cat_l, 0.0)
            if mass >= self.policy.tension_threshold:
                open_targets.append((cat_l, float(mass)))
        open_targets.sort(key=lambda item: (-item[1], item[0]))
        return open_targets

    def scan_epistemic_tension(self) -> dict[str, Any]:
        """Inspect relational graph tension and curiosity priorities to select the top target."""
        graph = self.soma.plasticity.graph
        max_nodes = max(8, len(graph.nodes))
        subgraph = graph.high_tension_subgraph(max_nodes=max_nodes)
        nodes = subgraph["nodes"]

        energies = [float(n.get("energy", 0.0)) for n in nodes]
        total_tension = float(sum(energies))
        max_tension = float(max(energies)) if energies else 0.0

        curiosity_priorities = self.soma.plasticity.curiosity_priorities()
        open_curiosity = self._open_curiosity_targets()

        target: dict[str, Any] | None = None
        for node in nodes:
            energy = float(node.get("energy", 0.0))
            if energy < self.policy.tension_threshold:
                break
            domain = _infer_node_domain(node, self.policy.allowed_domains)
            if domain is None:
                continue
            target = {
                "kind": "node",
                "node_id": str(node["id"]),
                "node_kind": str(node.get("kind", "entity")),
                "label": str(node.get("label", node["id"])),
                "domain": domain,
                "tension": energy,
                "attrs": dict(node.get("attrs") or {}),
            }
            break

        if target is None and open_curiosity:
            cat, score = open_curiosity[0]
            target = {
                "kind": "curiosity",
                "node_id": None,
                "node_kind": "curiosity",
                "label": cat,
                "domain": cat,
                "tension": float(score),
                "attrs": {"category": cat},
            }

        homeostatic = (max_tension < self.policy.tension_threshold) and (target is None)

        return {
            "total_tension": total_tension,
            "max_tension": max_tension,
            "high_tension_nodes": nodes,
            "curiosity_priorities": curiosity_priorities,
            "open_curiosity_targets": open_curiosity,
            "target": target,
            "homeostatic": bool(homeostatic),
        }

    # ------------------------------------------------------------ built-in probe

    def _run_builtin_probe(self, target: Mapping[str, Any], *, seed: int = 0) -> dict[str, Any]:
        """Run sandboxed DualLoopVerifierSynthesizer frontier synthesis on ``target['domain']``."""
        from egm.co_decode import DualLoopVerifierSynthesizer

        spec = _domain_spec(str(target.get("domain", "struct-layout")))
        synth = DualLoopVerifierSynthesizer(steps=100)
        res = synth.run_dual_loop(
            initial_observations=spec["initial_observations"],
            domain_nodes=spec["nodes"],
            domain_rels=spec["rels"],
            rule_fn=spec["rule_fn"],
            rounds=1,
            tasks_per_round=self.policy.tasks_per_cycle,
            seed=seed,
        )

        discoveries: list[dict[str, Any]] = []
        for s, rel, d, is_valid in res["discovered_observations"]:
            discoveries.append(
                {
                    "edge": [s, rel, d],
                    "valid": bool(is_valid),
                    "domain": spec["domain"],
                    "description": f"{s} --{rel}--> {d} ({'valid' if is_valid else 'invalid'})",
                }
            )

        verifier_pass_rate = float(res["final_heldout_accuracy"])
        verified = (not bool(res["collapsed"])) and bool(discoveries) and (verifier_pass_rate >= 0.5)
        return {
            "discoveries": discoveries,
            "verifier_pass_rate": verifier_pass_rate,
            "heldout_auroc": float(res["final_heldout_auroc"]),
            "verified": verified,
            "domain_verified": False,
            "resolved": False,
            "summary": (
                f"Synthesized & verified {len(discoveries)} frontier probes in {spec['domain']} "
                f"(heldout_acc={verifier_pass_rate:.2f}, auroc={res['final_heldout_auroc']:.2f})."
            ),
        }

    # ------------------------------------------------------------ single cycle

    def run_cycle(
        self,
        probe_fn: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
        *,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Execute one homeostatic curiosity cycle (or rest if already homeostatic)."""
        scan = self.scan_epistemic_tension()
        tension_before = float(scan["max_tension"])
        total_before = float(scan["total_tension"])

        if scan["homeostatic"] or scan["target"] is None:
            return {
                "status": "homeostatic",
                "target": None,
                "tension_before": tension_before,
                "tension_after": tension_before,
                "total_tension_before": total_before,
                "total_tension_after": total_before,
                "discoveries": [],
                "verifier_pass_rate": 1.0,
                "sandbox_only": self.policy.sandbox_only,
            }

        target = dict(scan["target"])
        probe_sandboxed = True
        if probe_fn is None:
            raw_probe = self._run_builtin_probe(target, seed=seed)
        elif self.policy.sandbox_only:
            if self.sandbox_runner is not None:
                raw_probe = dict(self.sandbox_runner(probe_fn, target))
            elif bool(getattr(probe_fn, "sandboxed", False)):
                raw_probe = dict(probe_fn(target))
            else:
                raise PermissionError(
                    "sandbox_only=True refuses an unsandboxed custom probe_fn; "
                    "pass a sandbox_runner, mark probe_fn.sandboxed = True, or set sandbox_only=False"
                )
        else:
            raw_probe = dict(probe_fn(target))
            probe_sandboxed = False

        raw_discoveries = raw_probe.get("discoveries") or []
        discoveries: list[Any] = list(raw_discoveries)

        if "verifier_pass_rate" in raw_probe and raw_probe["verifier_pass_rate"] is not None:
            verifier_pass_rate = float(raw_probe["verifier_pass_rate"])
        elif discoveries:
            passed_count = sum(
                1
                for item in discoveries
                if (item.get("passed", item.get("verified", True)) if isinstance(item, Mapping) else True)
            )
            verifier_pass_rate = float(passed_count / len(discoveries))
        else:
            verifier_pass_rate = 1.0 if raw_probe.get("verified") else 0.0

        if "domain_verified" in raw_probe and raw_probe["domain_verified"] is not None:
            domain_verified = bool(raw_probe["domain_verified"])
        else:
            domain_verified = probe_fn is not None

        if "resolved" in raw_probe and raw_probe["resolved"] is not None:
            should_resolve = bool(raw_probe["resolved"]) and domain_verified
        elif "verified" in raw_probe and raw_probe["verified"] is not None:
            should_resolve = bool(raw_probe["verified"]) and domain_verified
        else:
            should_resolve = domain_verified and bool(discoveries) and verifier_pass_rate >= 0.5

        node_id = target.get("node_id")
        domain = str(target.get("domain") or "uncategorized")

        if should_resolve:
            if node_id and node_id in self.soma.plasticity.graph.nodes:
                self.soma.plasticity.graph.resolve_node(node_id)
                attrs = self.soma.plasticity.graph.nodes[node_id]["attrs"]
                attrs["resolved_by"] = "homeostatic_daemon"
                attrs["resolution_domain"] = domain
                attrs["domain_verified"] = bool(domain_verified)
                attrs["probe_sandboxed"] = bool(probe_sandboxed)
            if target.get("kind") == "curiosity":
                self._resolved_curiosity_categories.add(domain.lower())
                self._save_resolved_categories()
            status = "resolved"
        else:
            status = "explored"

        # Record verified breakthroughs into Tier 3 plasticity + Tier 1 experience log
        summary_text = str(
            raw_probe.get("summary")
            or f"Curiosity probe on {node_id or domain} ({domain}): {len(discoveries)} discoveries "
               f"(pass_rate={verifier_pass_rate:.2f})."
        )
        prompt_text = f"[daemon:{domain}] resolve epistemic tension on {node_id or domain}"
        lesson_parts = [summary_text]
        for item in discoveries[:3]:
            if isinstance(item, Mapping):
                lesson_parts.append(str(item.get("description") or item.get("lesson") or item))
            else:
                lesson_parts.append(str(item))
        lesson_text = " | ".join(lesson_parts)

        eff_surprise = max(tension_before, self.soma.plasticity.surprise_threshold)
        self.soma.plasticity.scratchpad.update(prompt_text, lesson_text, surprise=eff_surprise)
        self.soma.plasticity.record_episode(
            prompt_text,
            summary_text,
            passed=should_resolve,
            surprise=eff_surprise,
            failure_mode="" if should_resolve else "unresolved_tension",
            category=domain,
            detail=lesson_text,
            session="daemon",
            epoch=self.soma.epoch["epoch"],
        )
        self.soma.plasticity.save()

        turn_id = self.soma.log.append(
            "turn",
            {
                "prompt": prompt_text,
                "response": summary_text,
                "source": "homeostatic_daemon",
                "target": target,
                "discoveries": discoveries,
                "verifier_pass_rate": verifier_pass_rate,
                "sandbox_only": self.policy.sandbox_only,
                "probe_sandboxed": probe_sandboxed,
                "domain_verified": bool(domain_verified),
            },
            session="daemon",
            epoch=self.soma.epoch["epoch"],
        )
        self.soma.log.append(
            "verdict",
            {
                "passed": bool(should_resolve),
                "verifier": "homeostatic_daemon",
                "detail": summary_text,
                "verifier_pass_rate": verifier_pass_rate,
                "discoveries_count": len(discoveries),
                "probe_sandboxed": probe_sandboxed,
                "domain_verified": bool(domain_verified),
            },
            session="daemon",
            epoch=self.soma.epoch["epoch"],
            ref=turn_id,
        )

        after = self.scan_epistemic_tension()
        return {
            "status": status,
            "target": target,
            "tension_before": tension_before,
            "tension_after": float(after["max_tension"]),
            "total_tension_before": total_before,
            "total_tension_after": float(after["total_tension"]),
            "discoveries": discoveries,
            "verifier_pass_rate": verifier_pass_rate,
            "seed": seed,
            "sandbox_only": self.policy.sandbox_only,
            "probe_sandboxed": probe_sandboxed,
        }

    # ------------------------------------------------------------ bounded loop

    def run(
        self,
        probe_fn: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
        *,
        max_cycles: int | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Run up to ``max_cycles`` within ``policy.max_wall_s``, stopping early at homeostasis."""
        t0 = time.monotonic()
        cycle_limit = self.policy.max_cycles if max_cycles is None else max(0, int(max_cycles))

        initial_scan = self.scan_epistemic_tension()
        cycles: list[dict[str, Any]] = []

        if not initial_scan["homeostatic"]:
            for idx in range(cycle_limit):
                if (time.monotonic() - t0) >= self.policy.max_wall_s:
                    break
                result = self.run_cycle(probe_fn=probe_fn, seed=seed + idx * 31)
                if result["status"] == "homeostatic":
                    break
                cycles.append(result)
                # Stop early as soon as homeostasis is reached
                post_scan = self.scan_epistemic_tension()
                if post_scan["homeostatic"]:
                    break

        final_scan = self.scan_epistemic_tension()
        elapsed_s = float(time.monotonic() - t0)
        homeostatic = bool(final_scan["homeostatic"])

        summary = {
            "ts": now(),
            "status": "homeostatic" if homeostatic else "budget_exhausted",
            "homeostatic": homeostatic,
            "cycles_run": len(cycles),
            "max_cycles": cycle_limit,
            "elapsed_s": round(elapsed_s, 6),
            "max_wall_s": float(self.policy.max_wall_s),
            "tension_before": float(initial_scan["max_tension"]),
            "tension_after": float(final_scan["max_tension"]),
            "total_tension_before": float(initial_scan["total_tension"]),
            "total_tension_after": float(final_scan["total_tension"]),
            "total_discoveries": sum(len(c["discoveries"]) for c in cycles),
            "resolved_targets": [
                (c["target"].get("node_id") or c["target"].get("domain"))
                for c in cycles
                if c["status"] == "resolved" and c.get("target")
            ],
            "sandbox_only": self.policy.sandbox_only,
            "cycles": cycles,
        }

        self.heartbeat_log_path.parent.mkdir(parents=True, exist_ok=True)
        append_jsonl(self.heartbeat_log_path, summary)
        return summary

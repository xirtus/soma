# SPDX-License-Identifier: GPL-3.0-or-later
"""Adaptive Epistemic Compute Governor, Auto-Tension Mining & Epistemic Ledger.

Wave 13 primitives connecting the Tier 1 World-Model Critic (:mod:`soma.critic`)
and Tier 3 Relational Context Graph (:mod:`soma.plasticity`) into an online
epistemic control loop:

- :class:`AdaptiveComputeGovernor`: Dynamic ``best_of="auto"`` compute governor
  that early-exits after 1 generation when the critic is confident, low-surprise,
  and no high-tension relational node is touched, or escalates up to ``max_n``
  candidates and reranks via the critic.
- :class:`AutoTensionMiner`: Extracts Rust/C compiler error codes, hardware
  faults, struct/function identifiers, hardware registers, and file/symbol
  references from verifier logs + prompts into :class:`RelationalGraph` tension
  nodes on failure, and resolves matching nodes on pass.
- :class:`EpistemicLedger`: Persistent ledger at
  ``<bundle>/plasticity/epistemic_ledger.json`` strictly separating
  ``open_ignorance`` (unverified failures/contradictions) from
  ``resolved_curiosity`` (verified breakthroughs) so idle daemons never
  self-trigger on their own resolved discoveries.
"""
from __future__ import annotations

import inspect
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

from .critic import CriticPrediction, WorldModelCritic
from .plasticity import RelationalGraph
from .util import atomic_write, now

LEDGER_SCHEMA = "soma.epistemic_ledger/0.1"

_DAEMON_SOURCES = frozenset({"daemon", "idle", "sleep", "curiosity", "self", "auto"})

MAX_ADAPTIVE_MAX_N = 64
MAX_TENSION_SCAN_CHARS = 200_000
MAX_TENSION_ENTITIES = 64
MAX_TENSION_EDGES = 512
MAX_TENSION_RESOLVE = 256
MAX_GRAPH_NODES = 4096
MAX_GRAPH_EDGES = 8192

# ---------------------------------------------------------------------------
# Extraction regexes for AutoTensionMiner
# ---------------------------------------------------------------------------

_RUST_ERR_CODE_RE = re.compile(r"\b(E\d{4})\b")
_CPU_FAULT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(#(?:DE|DB|NMI|BP|OF|BR|UD|NM|DF|TS|NP|SS|GP|PF|MF|AC|MC|XM|XF|VE|CP|SX))\b"
)
_PANIC_RE = re.compile(
    r"\b(PANIC|KERNEL_PANIC|SIGSEGV|SIGABRT|SIGBUS|SIGILL|SIGFPE)\b"
)
_PANICKED_AT_RE = re.compile(r"\bpanicked\s+at\b", re.IGNORECASE)

_STRUCT_DECL_RE = re.compile(
    r"\b(?:struct|enum|trait|union)\s+`?([A-Z_][A-Za-z0-9_]*)`?"
)
_FN_DECL_RE = re.compile(
    r"\b(?:fn|function)\s+`?([a-zA-Z_][A-Za-z0-9_]*)`?"
)
_METHOD_REF_RE = re.compile(
    r"\bmethod(?:\s+named)?\s+`([a-zA-Z_][A-Za-z0-9_]*)`"
)
_REGISTER_RE = re.compile(
    r"\b(BAR[0-5]|PKRU|CR[02348]|EFER|RFLAGS|EFLAGS|IDTR|GDTR|LDTR|MXCSR|XCR0|"
    r"APIC_BASE|MSR_[A-Z0-9_]+|IA32_[A-Z0-9_]+)\b"
)
_FILE_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])([A-Za-z0-9_./-]+\.(?:rs|c|h|cc|cpp|hpp|S|s|asm|ld|toml|py))\b"
)
_QUALIFIED_SYM_RE = re.compile(
    r"\b([a-zA-Z_][A-Za-z0-9_]*(?:::[a-zA-Z_][A-Za-z0-9_]*)+)\b"
)

_RUST_KEYWORDS = frozenset({
    "fn", "let", "mut", "pub", "impl", "struct", "enum", "trait", "mod",
    "use", "where", "match", "if", "else", "for", "while", "loop", "return",
    "self", "Self", "super", "crate", "async", "await", "unsafe", "const",
    "static", "type", "ref", "move", "in", "as", "dyn", "extern",
})


def _term_mentioned(text: str, term: str) -> bool:
    """Return True if ``term`` appears as a bounded identifier/token in ``text``."""
    t = term.strip()
    if len(t) < 2 or not text:
        return False
    prefix = r"(?<![A-Za-z0-9_])" if (t[0].isalnum() or t[0] == "_") else ""
    suffix = r"(?![A-Za-z0-9_])" if (t[-1].isalnum() or t[-1] == "_") else ""
    return re.search(prefix + re.escape(t) + suffix, text, re.IGNORECASE) is not None


def _call_generate_fn(generate_fn: Callable[..., Any], prompt: str, attempt_idx: int) -> str:
    """Invoke ``generate_fn`` flexibly whether it takes 0, 1 (prompt), or 2 (prompt, idx) args."""
    try:
        sig = inspect.signature(generate_fn)
    except (TypeError, ValueError):
        return str(generate_fn(prompt))

    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())

    if len(pos_params) >= 2:
        return str(generate_fn(prompt, attempt_idx))
    if len(pos_params) == 1 or has_varargs:
        return str(generate_fn(prompt))
    return str(generate_fn())


# ---------------------------------------------------------------------------
# 1. AdaptiveComputeGovernor
# ---------------------------------------------------------------------------


class AdaptiveComputeGovernor:
    """Dynamic ``best_of="auto"`` compute governor backed by critic + relational graph."""

    def __init__(
        self,
        *,
        max_n: int = 4,
        pass_threshold: float = 0.75,
        surprise_threshold: float = 0.35,
        tension_threshold: float = 0.4,
    ) -> None:
        if isinstance(max_n, bool) or not isinstance(max_n, int) or max_n < 1:
            raise ValueError(f"max_n must be an integer >= 1, got {max_n}")
        if max_n > MAX_ADAPTIVE_MAX_N:
            raise ValueError(f"max_n must be <= {MAX_ADAPTIVE_MAX_N}, got {max_n}")
        thresholds = {
            "pass_threshold": pass_threshold,
            "surprise_threshold": surprise_threshold,
            "tension_threshold": tension_threshold,
        }
        for name, value in thresholds.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            fval = float(value)
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"{name} must be a finite non-negative number")
            thresholds[name] = fval
        self.max_n = int(max_n)
        self.pass_threshold = float(thresholds["pass_threshold"])
        self.surprise_threshold = float(thresholds["surprise_threshold"])
        self.tension_threshold = float(thresholds["tension_threshold"])

    @staticmethod
    def _find_touched_high_tension_nodes(
        prompt: str,
        graph: RelationalGraph | None,
        tension_threshold: float,
    ) -> list[str]:
        if graph is None or not graph.nodes or not prompt:
            return []
        matches: list[tuple[float, str]] = []
        for scanned, (nid, node) in enumerate(graph.nodes.items()):
            if scanned >= MAX_GRAPH_NODES:
                break
            energy = float(node.get("energy", 0.0))
            if energy < tension_threshold:
                continue
            terms = [nid]
            label = str(node.get("label") or "")
            if label and label != nid:
                terms.append(label)
            if ":" in nid:
                suffix = nid.split(":", 1)[1]
                if suffix and suffix not in terms:
                    terms.append(suffix)
            if any(_term_mentioned(prompt, term) for term in terms):
                matches.append((energy, nid))
        matches.sort(key=lambda item: (-item[0], item[1]))
        return [nid for _, nid in matches]

    def generate_adaptive(
        self,
        prompt: str,
        *,
        generate_fn: Callable[..., Any],
        critic: WorldModelCritic,
        graph: RelationalGraph | None = None,
        max_n: int | None = None,
        pass_threshold: float | None = None,
        surprise_threshold: float | None = None,
        tension_threshold: float | None = None,
        handbook_hits: int = 0,
    ) -> dict[str, Any]:
        """Generate 1 candidate first; early-exit if confident & calm, else escalate to ``max_n``."""
        if max_n is None:
            eff_max_n = self.max_n
        elif isinstance(max_n, bool) or not isinstance(max_n, int):
            raise ValueError(f"max_n must be an integer >= 1, got {max_n}")
        else:
            eff_max_n = int(max_n)
        if eff_max_n < 1:
            raise ValueError(f"max_n must be >= 1, got {eff_max_n}")
        if eff_max_n > MAX_ADAPTIVE_MAX_N:
            raise ValueError(f"max_n must be <= {MAX_ADAPTIVE_MAX_N}, got {eff_max_n}")
        for name, value, default in (
            ("pass_threshold", pass_threshold, self.pass_threshold),
            ("surprise_threshold", surprise_threshold, self.surprise_threshold),
            ("tension_threshold", tension_threshold, self.tension_threshold),
        ):
            if value is None:
                fval = float(default)
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{name} must be a finite number")
                fval = float(value)
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"{name} must be a finite non-negative number")
            if name == "pass_threshold":
                eff_pass = fval
            elif name == "surprise_threshold":
                eff_surprise = fval
            else:
                eff_tension = fval

        cand1 = _call_generate_fn(generate_fn, prompt, 0)
        pred1: CriticPrediction = critic.predict(prompt, cand1, handbook_hits=handbook_hits)

        touched = self._find_touched_high_tension_nodes(prompt, graph, eff_tension)

        escalation_reasons: list[str] = []
        if pred1.pass_prob < eff_pass:
            escalation_reasons.append(f"low_pass_prob:{pred1.pass_prob:.3f}<{eff_pass:.3f}")
        if pred1.epistemic_surprise > eff_surprise:
            escalation_reasons.append(
                f"high_epistemic_surprise:{pred1.epistemic_surprise:.3f}>{eff_surprise:.3f}"
            )
        if touched:
            escalation_reasons.append("high_tension_nodes:" + ",".join(touched))

        if not escalation_reasons:
            return {
                "best_candidate": cand1,
                "best_prediction": pred1,
                "candidates_generated": 1,
                "early_exited": True,
                "escalation_reasons": [],
            }

        candidates = [cand1]
        for idx in range(1, eff_max_n):
            candidates.append(_call_generate_fn(generate_fn, prompt, idx))

        ranked = critic.rerank(prompt, candidates, handbook_hits=handbook_hits)
        best_idx, best_pred = ranked[0]
        return {
            "best_candidate": candidates[best_idx],
            "best_prediction": best_pred,
            "candidates_generated": len(candidates),
            "early_exited": False,
            "escalation_reasons": escalation_reasons,
        }


# ---------------------------------------------------------------------------
# 2. AutoTensionMiner
# ---------------------------------------------------------------------------


class AutoTensionMiner:
    """Mines compiler/runtime diagnostics and prompts into :class:`RelationalGraph` tension."""

    @staticmethod
    def _extract_entities(prompt: str, error_log: str) -> list[tuple[str, str, str]]:
        """Extract ordered unique ``(node_id, kind, label)`` tuples from error_log + prompt."""
        combined = f"{error_log or ''}\n{prompt or ''}"[:MAX_TENSION_SCAN_CHARS]
        seen: set[str] = set()
        out: list[tuple[str, str, str]] = []

        def _add(node_id: str, kind: str, label: str) -> None:
            if len(out) >= MAX_TENSION_ENTITIES:
                return
            if node_id not in seen:
                seen.add(node_id)
                out.append((node_id, kind, label))

        # 1. Rust/C compiler error codes, CPU faults, panics
        for m in _RUST_ERR_CODE_RE.finditer(combined):
            if len(out) >= MAX_TENSION_ENTITIES:
                break
            code = m.group(1)
            _add(f"error:{code}", "invariant", code)
        for m in _CPU_FAULT_RE.finditer(combined):
            if len(out) >= MAX_TENSION_ENTITIES:
                break
            fault = m.group(1)
            _add(f"error:{fault}", "invariant", fault)
        for m in _PANIC_RE.finditer(combined):
            if len(out) >= MAX_TENSION_ENTITIES:
                break
            sig = m.group(1)
            _add(f"error:{sig}", "invariant", sig)
        if _PANICKED_AT_RE.search(combined) and len(out) < MAX_TENSION_ENTITIES:
            _add("error:PANIC", "invariant", "PANIC")

        # 2. Struct / enum / trait identifiers
        for m in _STRUCT_DECL_RE.finditer(combined):
            if len(out) >= MAX_TENSION_ENTITIES:
                break
            name = m.group(1)
            if name not in _RUST_KEYWORDS:
                _add(f"struct:{name}", "struct", name)

        # 3. Function / method identifiers
        for m in _FN_DECL_RE.finditer(combined):
            if len(out) >= MAX_TENSION_ENTITIES:
                break
            name = m.group(1)
            if name not in _RUST_KEYWORDS:
                _add(f"fn:{name}", "entity", name)
        for m in _METHOD_REF_RE.finditer(combined):
            if len(out) >= MAX_TENSION_ENTITIES:
                break
            name = m.group(1)
            if name not in _RUST_KEYWORDS:
                _add(f"fn:{name}", "entity", name)

        # 4. Hardware registers
        for m in _REGISTER_RE.finditer(combined):
            if len(out) >= MAX_TENSION_ENTITIES:
                break
            reg = m.group(1)
            _add(f"register:{reg}", "register", reg)

        # 5. File references
        for m in _FILE_REF_RE.finditer(combined):
            if len(out) >= MAX_TENSION_ENTITIES:
                break
            fpath = m.group(1).lstrip("./")
            if fpath:
                _add(f"file:{fpath}", "file", fpath)

        # 6. Qualified symbol paths (e.g. mm::paging::map_page)
        for m in _QUALIFIED_SYM_RE.finditer(combined):
            if len(out) >= MAX_TENSION_ENTITIES:
                break
            sym = m.group(1)
            if sym not in _RUST_KEYWORDS:
                _add(f"symbol:{sym}", "entity", sym)

        return out

    @classmethod
    def mine_verdict_into_graph(
        cls,
        graph: RelationalGraph,
        *,
        prompt: str,
        error_log: str,
        passed: bool,
        default_energy: float = 0.85,
    ) -> list[str]:
        """Upsert/propagate tension nodes on failure, or resolve matching nodes on pass."""
        extracted = cls._extract_entities(prompt, error_log)

        if not passed:
            if isinstance(default_energy, bool) or not isinstance(default_energy, (int, float)):
                raise ValueError("default_energy must be a finite number")
            energy = float(default_energy)
            if not math.isfinite(energy) or energy < 0.0:
                raise ValueError("default_energy must be a finite non-negative number")
            energy = min(1.0, energy)
            affected: list[str] = []
            error_ids: list[str] = []
            file_ids: list[str] = []
            symbol_ids: list[str] = []

            for node_id, kind, label in extracted:
                leading_new_node = node_id not in graph.nodes and len(graph.nodes) >= MAX_GRAPH_NODES
                if leading_new_node:
                    continue
                existing = graph.nodes.get(node_id)
                eff_energy = max(float(existing["energy"]), energy) if existing else energy
                graph.upsert_node(
                    node_id,
                    kind,
                    label=label,
                    energy=eff_energy,
                    attrs={"source": "auto_tension_miner"},
                )
                affected.append(node_id)
                if node_id.startswith("error:"):
                    error_ids.append(node_id)
                elif kind == "file":
                    file_ids.append(node_id)
                else:
                    symbol_ids.append(node_id)

            existing_edges = {(e["src"], e["dst"], e["rel"]) for e in graph.edges}
            total_edges = len(existing_edges)
            added_edges = 0

            def _link(src: str, dst: str, rel: str, weight: float) -> None:
                nonlocal added_edges, total_edges
                key = (src, dst, rel)
                if key in existing_edges:
                    return
                if added_edges >= MAX_TENSION_EDGES or total_edges >= MAX_GRAPH_EDGES:
                    return
                if src not in graph.nodes or dst not in graph.nodes:
                    return
                graph.add_edge(src, dst, rel, weight=weight)
                existing_edges.add(key)
                added_edges += 1
                total_edges += 1

            # Link symbols and files to violated errors
            for err_id in error_ids:
                for target_id in symbol_ids + file_ids:
                    _link(target_id, err_id, "violates", 0.9)

            # Link files to symbols and symbols to the primary symbol
            for f_id in file_ids:
                for sym_id in symbol_ids:
                    _link(f_id, sym_id, "relates_to", 0.7)
            if len(symbol_ids) > 1:
                anchor = symbol_ids[0]
                for other in symbol_ids[1:]:
                    _link(anchor, other, "relates_to", 0.65)
            elif not symbol_ids and len(file_ids) > 1:
                anchor = file_ids[0]
                for other in file_ids[1:]:
                    _link(anchor, other, "relates_to", 0.65)

            graph.propagate_tension()
            return affected

        # Passed: resolve all matching existing nodes
        combined = f"{error_log or ''}\n{prompt or ''}"[:MAX_TENSION_SCAN_CHARS]
        to_resolve: list[str] = []
        seen_resolve: set[str] = set()

        for node_id, _, _ in extracted:
            if len(to_resolve) >= MAX_TENSION_RESOLVE:
                break
            if node_id in graph.nodes and node_id not in seen_resolve:
                seen_resolve.add(node_id)
                to_resolve.append(node_id)

        for scanned, (nid, node) in enumerate(graph.nodes.items()):
            if scanned >= MAX_GRAPH_NODES or len(to_resolve) >= MAX_TENSION_RESOLVE:
                break
            if nid in seen_resolve:
                continue
            terms = [nid]
            label = str(node.get("label") or "")
            if label and label != nid:
                terms.append(label)
            if ":" in nid:
                suffix = nid.split(":", 1)[1]
                if suffix and suffix not in terms:
                    terms.append(suffix)
            if any(_term_mentioned(combined, term) for term in terms):
                seen_resolve.add(nid)
                to_resolve.append(nid)

        for nid in to_resolve:
            graph.resolve_node(nid)
        return to_resolve


# ---------------------------------------------------------------------------
# 3. EpistemicLedger
# ---------------------------------------------------------------------------


def _infer_domain(topic: str) -> str:
    """Infer a coarse domain name from a structured topic string."""
    t = topic.strip()
    for sep in (":", "/"):
        if sep in t:
            head = t.split(sep, 1)[0].strip()
            if head:
                return head.lower()
    return t.lower()


def _domain_matches(entry: dict[str, Any], domain: str) -> bool:
    dom = domain.strip().lower()
    if not dom:
        return False
    entry_dom = str(entry.get("domain") or "").strip().lower()
    if entry_dom == dom:
        return True
    topic_low = str(entry.get("topic") or "").strip().lower()
    if topic_low == dom:
        return True
    if topic_low.startswith((f"{dom}:", f"{dom}/", f"{dom}.")):
        return True
    return re.search(rf"(?<![a-z0-9]){re.escape(dom)}(?![a-z0-9])", topic_low) is not None


class EpistemicLedger:
    """Persistent ledger strictly separating open ignorance from resolved curiosity."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path: Path | None = self._resolve_file(path) if path is not None else None
        self.open_ignorance: dict[str, dict[str, Any]] = {}
        self.resolved_curiosity: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _resolve_file(path: str | Path) -> Path:
        p = Path(path)
        if p.suffix == ".json":
            return p
        if p.name == "plasticity":
            return p / "epistemic_ledger.json"
        if p.suffix == ".soma" or (p / "plasticity").is_dir():
            return p / "plasticity" / "epistemic_ledger.json"
        return p / "epistemic_ledger.json"

    def record_open(
        self,
        topic: str,
        *,
        tension: float,
        source: str = "user",
        domain: str = "",
    ) -> dict[str, Any] | None:
        """Record an unverified failure/contradiction in ``open_ignorance``.

        Idle/daemon sources cannot re-open a topic already verified in
        ``resolved_curiosity``, preventing self-triggering loops.
        """
        key = topic.strip()
        if not key:
            raise ValueError("topic must be non-empty")
        t_val = max(0.0, float(tension))
        src = (source or "user").strip()

        if key in self.resolved_curiosity:
            if src.lower() in _DAEMON_SOURCES:
                return None
            # Explicit user/verifier regression moves topic back to open_ignorance
            del self.resolved_curiosity[key]

        ts = now()
        existing = self.open_ignorance.get(key)
        eff_domain = domain.strip().lower() or (existing["domain"] if existing else _infer_domain(key))
        entry = {
            "topic": key,
            "domain": eff_domain,
            "tension": max(float(existing["tension"]), t_val) if existing else t_val,
            "source": src,
            "attempts": int(existing.get("attempts", 0)) + 1 if existing else 1,
            "opened_at": existing["opened_at"] if existing else ts,
            "updated_at": ts,
        }
        self.open_ignorance[key] = entry
        return dict(entry)

    def mark_resolved(
        self,
        topic: str,
        *,
        verifier: str,
        evidence: str = "",
        domain: str = "",
    ) -> dict[str, Any]:
        """Promote ``topic`` out of ``open_ignorance`` into ``resolved_curiosity``."""
        key = topic.strip()
        if not key:
            raise ValueError("topic must be non-empty")
        ver = verifier.strip()
        if not ver:
            raise ValueError("verifier must be non-empty")

        prev_open = self.open_ignorance.pop(key, None)
        eff_domain = (
            domain.strip().lower()
            or (prev_open["domain"] if prev_open else "")
            or _infer_domain(key)
        )
        entry = {
            "topic": key,
            "domain": eff_domain,
            "verifier": ver,
            "evidence": evidence.strip(),
            "resolved_at": now(),
            "previous_tension": float(prev_open["tension"]) if prev_open else 0.0,
            "source": str(prev_open["source"]) if prev_open else "verifier",
        }
        self.resolved_curiosity[key] = entry
        return dict(entry)

    def open_targets(self, *, min_tension: float = 0.0) -> list[dict[str, Any]]:
        """Return unresolved ``open_ignorance`` items ordered by descending tension."""
        floor = float(min_tension)
        items = [
            dict(entry)
            for topic, entry in self.open_ignorance.items()
            if topic not in self.resolved_curiosity and float(entry.get("tension", 0.0)) >= floor
        ]
        items.sort(key=lambda e: (-float(e.get("tension", 0.0)), str(e.get("topic", ""))))
        return items

    def should_compile_organ(self, domain: str, *, threshold: int = 3) -> bool:
        """Return True once ``threshold`` verified breakthroughs accumulate in ``domain``."""
        verified_count = sum(
            1
            for entry in self.resolved_curiosity.values()
            if str(entry.get("verifier") or "").strip() and _domain_matches(entry, domain)
        )
        return verified_count >= int(threshold)

    def save(self, path: str | Path | None = None) -> Path:
        """Atomically persist the ledger to JSON."""
        if path is not None:
            target = self._resolve_file(path)
            if self.path is None:
                self.path = target
        elif self.path is not None:
            target = self.path
        else:
            raise ValueError("No path configured for EpistemicLedger.save()")

        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": LEDGER_SCHEMA,
            "updated_at": now(),
            "open_ignorance": self.open_ignorance,
            "resolved_curiosity": self.resolved_curiosity,
        }
        atomic_write(target, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return target

    @classmethod
    def load(cls, path: str | Path) -> EpistemicLedger:
        """Load a persisted ledger (returns an empty ledger bound to ``path`` if absent)."""
        target = cls._resolve_file(path)
        ledger = cls(target)
        if not target.exists():
            return ledger
        raw = json.loads(target.read_text("utf-8"))
        if isinstance(raw, dict):
            resolved = raw.get("resolved_curiosity", {})
            open_ig = raw.get("open_ignorance", {})
            if isinstance(resolved, dict):
                ledger.resolved_curiosity = {str(k): dict(v) for k, v in resolved.items()}
            if isinstance(open_ig, dict):
                # Enforce strict disjointness: resolved discoveries never remain open
                ledger.open_ignorance = {
                    str(k): dict(v)
                    for k, v in open_ig.items()
                    if str(k) not in ledger.resolved_curiosity
                }
        return ledger

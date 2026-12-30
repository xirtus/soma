# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 22: Live SSE Epistemic Event Bus & Adaptive Compute Middleware.

Bridges the online epistemic control loop (:mod:`soma.epistemic_stream`) with
live Server-Sent Events (SSE) telemetry for the Soma Living Server:

- :class:`EpistemicEventBus`: Thread-safe pub/sub event bus backed by a bounded
  ring buffer (``max_history=200``) and strict SSE wire formatting
  (``event: <type>\\ndata: <json>\\n\\n``).
- :class:`AdaptiveLivingController`: Middleware wrapping :class:`Soma`,
  :class:`AdaptiveComputeGovernor`, :class:`AutoTensionMiner`,
  :class:`EpistemicLedger`, and :class:`EpistemicEventBus` to serve adaptive
  ``best_of="auto"`` chat turns and stream live verdict + relational tension
  updates while monitoring the open-ignorance sleep trigger threshold.
"""
from __future__ import annotations

import copy
import json
import math
import queue
import threading
from collections import deque
from typing import Any, Callable

from .epistemic_stream import (
    AdaptiveComputeGovernor,
    AutoTensionMiner,
    EpistemicLedger,
)
from .orchestrator import Soma
from .plasticity import NODE_KINDS
from .util import now

_SENSITIVE_EVENT_KEYS = frozenset({"prompt", "response", "error_log"})
_REDACTED = "[redacted]"


class SubscriberLimitError(RuntimeError):
    """Raised when the maximum number of concurrent SSE subscribers is reached."""


def _sanitize_event_payload(value: Any) -> Any:
    """Recursively redact sensitive prompt/response text from SSE payloads."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if k in _SENSITIVE_EVENT_KEYS and v not in (None, ""):
                out[k] = _REDACTED
            else:
                out[k] = _sanitize_event_payload(v)
        return out
    if isinstance(value, list):
        return [_sanitize_event_payload(v) for v in value]
    return value


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class EpistemicEventBus:
    """Thread-safe pub/sub event bus with bounded ring-buffer history and SSE formatting."""

    def __init__(
        self,
        *,
        max_history: int = 200,
        max_queue_size: int = 256,
        max_subscribers: int = 32,
    ) -> None:
        if max_history < 1:
            raise ValueError(f"max_history must be >= 1, got {max_history}")
        if max_queue_size < 1:
            raise ValueError(f"max_queue_size must be >= 1, got {max_queue_size}")
        if max_subscribers < 1:
            raise ValueError(f"max_subscribers must be >= 1, got {max_subscribers}")
        self.max_history = int(max_history)
        self.max_queue_size = int(max_queue_size)
        self.max_subscribers = int(max_subscribers)
        self._lock = threading.RLock()
        self._history: deque[dict[str, Any]] = deque(maxlen=self.max_history)
        self._subscribers: set[queue.Queue[dict[str, Any]]] = set()
        self._seq: int = 0

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def publish(self, event_type: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Publish an event to the ring buffer and all active subscribers.

        Sequence assignment, deep-copy sanitization, history append, and subscriber
        enqueue all happen under the bus lock so concurrent publishers deliver events
        in strict id order. Sensitive prompt/response payload fields are redacted
        before storage or delivery.
        """
        etype = str(event_type or "").strip()
        if not etype:
            raise ValueError("event_type must be a non-empty string")

        with self._lock:
            self._seq += 1
            raw_payload = copy.deepcopy(payload) if payload is not None else {}
            event: dict[str, Any] = {
                "id": self._seq,
                "type": etype,
                "ts": now(),
                "payload": _sanitize_event_payload(raw_payload),
            }
            self._history.append(event)
            for sub_q in list(self._subscribers):
                self._enqueue_nonblocking(sub_q, copy.deepcopy(event))

        return copy.deepcopy(event)

    @staticmethod
    def _enqueue_nonblocking(sub_q: queue.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        """Deliver to a subscriber queue without ever blocking the publisher."""
        try:
            sub_q.put_nowait(event)
            return
        except queue.Full:
            pass
        try:
            sub_q.get_nowait()
        except queue.Empty:
            pass
        try:
            sub_q.put_nowait(event)
        except queue.Full:
            pass

    def subscribe(
        self,
        *,
        replay: int = 0,
        after_id: int | None = None,
    ) -> queue.Queue[dict[str, Any]]:
        """Register a new subscriber queue, optionally pre-populated with recent events.

        ``after_id`` implements SSE ``Last-Event-ID`` resume semantics, replaying only
        buffered events with a strictly greater id. Replay enqueue and subscriber
        registration happen under the same lock as publish, preserving event order.
        """
        replay_count = int(replay)
        if replay_count < 0:
            raise ValueError("replay must be >= 0")
        with self._lock:
            if len(self._subscribers) >= self.max_subscribers:
                raise SubscriberLimitError(
                    f"maximum SSE subscribers ({self.max_subscribers}) reached"
                )
            if after_id is not None:
                events = [
                    copy.deepcopy(ev)
                    for ev in self._history
                    if int(ev.get("id", 0)) > int(after_id)
                ]
                if replay_count > 0:
                    events = events[-replay_count:]
            elif replay_count > 0:
                events = [copy.deepcopy(ev) for ev in list(self._history)[-replay_count:]]
            else:
                events = []
            q: queue.Queue[dict[str, Any]] = queue.Queue(
                maxsize=max(self.max_queue_size, len(events))
            )
            for ev in events:
                self._enqueue_nonblocking(q, ev)
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        """Remove a subscriber queue from the bus (idempotent)."""
        with self._lock:
            self._subscribers.discard(q)

    def recent(self, n: int = 20) -> list[dict[str, Any]]:
        """Return up to the ``n`` most recent events in chronological order."""
        count = int(n)
        if count <= 0:
            return []
        with self._lock:
            return [copy.deepcopy(ev) for ev in list(self._history)[-count:]]

    @staticmethod
    def format_sse(event: dict[str, Any]) -> bytes:
        """Encode an event dict into standard SSE wire bytes: ``event: <type>\\ndata: <json>\\n\\n``."""
        etype = str(event.get("type") or "message").replace("\r", " ").replace("\n", " ").strip()
        if not etype:
            etype = "message"
        data_json = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        lines = [f"event: {etype}"]
        if event.get("id") is not None:
            event_id = str(event["id"]).replace("\r", " ").replace("\n", " ").strip()
            if event_id:
                lines.append(f"id: {event_id}")
        lines.append(f"data: {data_json}")
        return ("\n".join(lines) + "\n\n").encode("utf-8")


class AdaptiveLivingController:
    """Adaptive compute & epistemic streaming middleware over a live :class:`Soma` organism."""

    def __init__(
        self,
        soma: Soma,
        *,
        governor: AdaptiveComputeGovernor | None = None,
        miner: AutoTensionMiner | type[AutoTensionMiner] | None = None,
        ledger: EpistemicLedger | None = None,
        bus: EpistemicEventBus | None = None,
        sleep_open_threshold: int = 3,
    ) -> None:
        if sleep_open_threshold < 1:
            raise ValueError(f"sleep_open_threshold must be >= 1, got {sleep_open_threshold}")
        self.soma = soma
        self.governor = governor if governor is not None else AdaptiveComputeGovernor()
        self.miner = miner if miner is not None else AutoTensionMiner
        self.ledger = ledger if ledger is not None else EpistemicLedger.load(soma.bundle.root)
        self.bus = bus if bus is not None else EpistemicEventBus()
        self.sleep_open_threshold = int(sleep_open_threshold)
        self._lock = threading.RLock()

    def should_trigger_sleep(
        self,
        *,
        threshold: int | None = None,
        min_tension: float = 0.0,
    ) -> bool:
        """Return True when unresolved open-ignorance count reaches the sleep threshold."""
        eff_threshold = self.sleep_open_threshold if threshold is None else int(threshold)
        if eff_threshold < 1:
            raise ValueError(f"threshold must be >= 1, got {eff_threshold}")
        with self._lock:
            return len(self.ledger.open_targets(min_tension=min_tension)) >= eff_threshold

    def handle_chat_adaptive(
        self,
        prompt: str,
        *,
        generate_fn: Callable[..., Any],
        max_n: int = 4,
        session: str = "",
        role: str = "chat",
        pass_threshold: float | None = None,
        surprise_threshold: float | None = None,
        tension_threshold: float | None = None,
        crafts: list[str] | None = None,
        routed: list[str] | None = None,
        organs: list[str] | None = None,
        organs_routed: list[str] | None = None,
        skills: list[str] | None = None,
        endpoint: str = "",
        model: str = "",
        usage: dict[str, Any] | None = None,
        usage_by_candidate: dict[str, dict[str, Any]] | None = None,
        combined_system: str = "",
    ) -> dict[str, Any]:
        """Run adaptive best-of-N generation and publish a ``generation`` SSE event."""
        with self._lock:
            self.soma.reload()
            handbook_hits = len(self.soma._handbook_facts(prompt))
            gen_result = self.governor.generate_adaptive(
                prompt,
                generate_fn=generate_fn,
                critic=self.soma.critic,
                graph=self.soma.plasticity.graph,
                max_n=max_n,
                pass_threshold=pass_threshold,
                surprise_threshold=surprise_threshold,
                tension_threshold=tension_threshold,
                handbook_hits=handbook_hits,
            )

            best_candidate = str(gen_result["best_candidate"])
            best_pred = gen_result["best_prediction"]
            candidates_generated = int(gen_result["candidates_generated"])
            early_exited = bool(gen_result["early_exited"])
            escalation_reasons = list(gen_result["escalation_reasons"])

            best_usage = dict(usage or {})
            if not best_usage and usage_by_candidate:
                best_usage = dict(usage_by_candidate.get(best_candidate) or {})
            if not best_usage:
                p_toks = _estimate_tokens(combined_system) + _estimate_tokens(prompt)
                c_toks = _estimate_tokens(best_candidate)
                best_usage = {
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                }

            provenance_crafts = list(crafts or [])
            provenance_routed = list(routed or [])
            provenance_organs = list(organs or [])
            provenance_organs_routed = list(
                organs_routed if organs_routed is not None else organs or []
            )
            provenance_skills = list(skills or [])
            endpoint_field = str(endpoint or "").strip() or "adaptive_controller"
            model_field = (
                str(model or "").strip()
                or str((self.soma.epoch.get("spine") or {}).get("model_id") or "soma")
            )

            turn_id = self.soma.log.append(
                "turn",
                {
                    "prompt": prompt,
                    "response": best_candidate,
                    "role": role,
                    "endpoint": endpoint_field,
                    "model": model_field,
                    "skills": provenance_skills,
                    "routed": provenance_routed,
                    "organs": provenance_organs,
                    "organs_routed": provenance_organs_routed,
                    "organs_executed": [],
                    "usage": best_usage,
                    "best_of_n": candidates_generated,
                    "early_exited": early_exited,
                    "escalation_reasons": escalation_reasons,
                    "critic": {
                        "pass_prob": float(best_pred.pass_prob),
                        "failure_mode": str(best_pred.failure_mode),
                        "epistemic_surprise": float(best_pred.epistemic_surprise),
                        "score": float(best_pred.score),
                    },
                },
                session=session,
                epoch=int(self.soma.epoch["epoch"]),
                crafts=provenance_crafts,
            )

        event = self.bus.publish(
            "generation",
            {
                "turn_id": turn_id,
                "prompt": prompt,
                "response": best_candidate,
                "early_exited": early_exited,
                "candidates_generated": candidates_generated,
                "max_n": int(max_n),
                "escalation_reasons": escalation_reasons,
                "pass_prob": float(best_pred.pass_prob),
                "epistemic_surprise": float(best_pred.epistemic_surprise),
                "failure_mode": str(best_pred.failure_mode),
                "critic_score": float(best_pred.score),
                "handbook_hits": handbook_hits,
            },
        )

        return {
            "turn_id": turn_id,
            "best_candidate": best_candidate,
            "best_prediction": best_pred,
            "candidates_generated": candidates_generated,
            "early_exited": early_exited,
            "escalation_reasons": escalation_reasons,
            "pass_prob": float(best_pred.pass_prob),
            "epistemic_surprise": float(best_pred.epistemic_surprise),
            "failure_mode": str(best_pred.failure_mode),
            "critic_score": float(best_pred.score),
            "event": event,
        }

    def handle_verdict_stream(
        self,
        turn_id: str,
        *,
        prompt: str,
        error_log: str,
        passed: bool,
        verifier: str = "cargo",
        response: str = "",
        failure_mode: str = "",
        category: str = "",
        session: str = "",
        source: str = "verifier",
        default_energy: float = 0.85,
        node_id: str = "",
        node_kind: str = "entity",
        node_label: str = "",
        node_energy: float | None = None,
    ) -> dict[str, Any]:
        """Ingest a verifier verdict, mine tension into the graph, update ledger, and emit SSE events."""
        if not isinstance(passed, bool):
            raise ValueError("passed must be a boolean")
        passed_bool = passed
        ver = str(verifier or "cargo").strip() or "cargo"
        if isinstance(default_energy, bool) or not isinstance(default_energy, (int, float)):
            raise ValueError("default_energy must be a finite number")
        eff_default_energy = float(default_energy)
        if not math.isfinite(eff_default_energy) or eff_default_energy < 0.0:
            raise ValueError("default_energy must be a finite non-negative number")
        eff_default_energy = min(1.0, eff_default_energy)
        node_id_norm = str(node_id or "").strip()
        eff_node_energy: float | None = None
        if node_id_norm and not passed_bool:
            if node_energy is None:
                eff_node_energy = eff_default_energy or 0.85
            else:
                if isinstance(node_energy, bool) or not isinstance(node_energy, (int, float)):
                    raise ValueError("node_energy must be a finite number")
                eff_node_energy = float(node_energy)
                if not math.isfinite(eff_node_energy) or eff_node_energy < 0.0 or eff_node_energy > 1.0:
                    raise ValueError("node_energy must be a finite number between 0 and 1")
                if eff_node_energy <= 0.0:
                    eff_node_energy = eff_default_energy or 0.85

        with self._lock:
            self.soma.reload()
            if turn_id and (not prompt or not response or not category):
                turn = self.soma.log.get(turn_id)
                if isinstance(turn, dict):
                    td = turn.get("data") if isinstance(turn.get("data"), dict) else {}
                    if not prompt:
                        prompt = str(td.get("prompt") or "")
                    if not response:
                        response = str(td.get("response") or "")
                    if not category:
                        tag = td.get("task") or {}
                        if isinstance(tag, dict):
                            category = str(tag.get("family") or tag.get("kind") or "")

            verdict_id = self.soma.record_verdict(
                turn_id,
                passed_bool,
                verifier=ver,
                detail=error_log,
                session=session,
                prompt=prompt,
                response=response,
                failure_mode=failure_mode,
                category=category,
            )

            graph = self.soma.plasticity.graph
            affected_nodes = list(
                self.miner.mine_verdict_into_graph(
                    graph,
                    prompt=prompt,
                    error_log=error_log,
                    passed=passed_bool,
                    default_energy=eff_default_energy,
                )
            )
            if node_id_norm:
                kind = str(node_kind or "entity")
                if kind not in NODE_KINDS:
                    kind = "entity"
                label = str(node_label or "").strip() or node_id_norm
                if passed_bool:
                    graph.resolve_node(node_id_norm)
                else:
                    graph.upsert_node(
                        node_id_norm,
                        kind,
                        label=label,
                        energy=float(eff_node_energy if eff_node_energy is not None else eff_default_energy),
                        attrs={
                            "turn_id": turn_id,
                            "failure_mode": failure_mode,
                            "category": category,
                        },
                    )
                    graph.propagate_tension()
                if node_id_norm not in affected_nodes and (not passed_bool or node_id_norm in graph.nodes):
                    affected_nodes.append(node_id_norm)

            if not passed_bool:
                topics = affected_nodes or [f"verdict:{turn_id or verdict_id}"]
                for nid in topics:
                    node = graph.nodes.get(nid)
                    energy = float(node["energy"]) if node is not None else float(eff_default_energy)
                    self.ledger.record_open(
                        nid,
                        tension=energy,
                        source=source,
                        domain=category,
                    )
            else:
                for nid in affected_nodes:
                    self.ledger.mark_resolved(
                        nid,
                        verifier=ver,
                        evidence=(error_log or prompt)[:200],
                        domain=category,
                    )

            self.soma.plasticity.save()
            self.soma.critic.save(self.soma.world_model_dir)
            if self.ledger.path is not None:
                self.ledger.save()

            open_ignorance_count = len(self.ledger.open_targets())
            resolved_curiosity_count = len(self.ledger.resolved_curiosity)
            trigger_sleep = open_ignorance_count >= self.sleep_open_threshold
            high_tension = graph.high_tension_subgraph(max_nodes=12)
            node_count = len(graph.nodes)
            edge_count = len(graph.edges)

        verdict_event = self.bus.publish(
            "verdict",
            {
                "verdict_id": verdict_id,
                "turn_id": turn_id,
                "passed": passed_bool,
                "verifier": ver,
                "affected_nodes": list(affected_nodes),
                "open_ignorance_count": open_ignorance_count,
                "resolved_curiosity_count": resolved_curiosity_count,
                "should_trigger_sleep": trigger_sleep,
            },
        )

        tension_event = self.bus.publish(
            "tension_update",
            {
                "turn_id": turn_id,
                "passed": passed_bool,
                "affected_nodes": list(affected_nodes),
                "node_count": node_count,
                "edge_count": edge_count,
                "high_tension": high_tension,
                "open_ignorance_count": open_ignorance_count,
                "sleep_threshold": self.sleep_open_threshold,
                "should_trigger_sleep": trigger_sleep,
            },
        )

        return {
            "verdict_id": verdict_id,
            "turn_id": turn_id,
            "passed": passed_bool,
            "verifier": ver,
            "affected_nodes": list(affected_nodes),
            "open_ignorance_count": open_ignorance_count,
            "resolved_curiosity_count": resolved_curiosity_count,
            "should_trigger_sleep": trigger_sleep,
            "verdict_event": verdict_event,
            "tension_event": tension_event,
        }

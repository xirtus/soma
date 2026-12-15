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

import json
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
from .util import now


class EpistemicEventBus:
    """Thread-safe pub/sub event bus with bounded ring-buffer history and SSE formatting."""

    def __init__(self, *, max_history: int = 200, max_queue_size: int = 256) -> None:
        if max_history < 1:
            raise ValueError(f"max_history must be >= 1, got {max_history}")
        if max_queue_size < 1:
            raise ValueError(f"max_queue_size must be >= 1, got {max_queue_size}")
        self.max_history = int(max_history)
        self.max_queue_size = int(max_queue_size)
        self._lock = threading.RLock()
        self._history: deque[dict[str, Any]] = deque(maxlen=self.max_history)
        self._subscribers: set[queue.Queue[dict[str, Any]]] = set()
        self._seq: int = 0

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def publish(self, event_type: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Publish an event to the ring buffer and all active subscribers."""
        etype = str(event_type or "").strip()
        if not etype:
            raise ValueError("event_type must be a non-empty string")

        with self._lock:
            self._seq += 1
            event: dict[str, Any] = {
                "id": self._seq,
                "type": etype,
                "ts": now(),
                "payload": dict(payload) if payload is not None else {},
            }
            self._history.append(event)
            subscribers = list(self._subscribers)

        for sub_q in subscribers:
            self._enqueue_nonblocking(sub_q, dict(event))

        return dict(event)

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

    def subscribe(self, *, replay: int = 0) -> queue.Queue[dict[str, Any]]:
        """Register a new subscriber queue, optionally pre-populated with recent events."""
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=self.max_queue_size)
        with self._lock:
            if replay > 0:
                for ev in list(self._history)[-int(replay) :]:
                    self._enqueue_nonblocking(q, dict(ev))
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
            return [dict(ev) for ev in list(self._history)[-count:]]

    @staticmethod
    def format_sse(event: dict[str, Any]) -> bytes:
        """Encode an event dict into standard SSE wire bytes: ``event: <type>\\ndata: <json>\\n\\n``."""
        etype = str(event.get("type") or "message").replace("\r", " ").replace("\n", " ").strip()
        if not etype:
            etype = "message"
        data_json = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        return f"event: {etype}\ndata: {data_json}\n\n".encode("utf-8")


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
        tap_failure_fn: Callable[[str, str], float] | None = None,
        tap_failure_threshold: float = 0.5,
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
                tap_failure_fn=tap_failure_fn,
                tap_failure_threshold=tap_failure_threshold,
            )

            best_candidate = str(gen_result["best_candidate"])
            best_pred = gen_result["best_prediction"]
            candidates_generated = int(gen_result["candidates_generated"])
            early_exited = bool(gen_result["early_exited"])
            escalation_reasons = list(gen_result["escalation_reasons"])

            turn_id = self.soma.log.append(
                "turn",
                {
                    "prompt": prompt,
                    "response": best_candidate,
                    "role": role,
                    "endpoint": "adaptive_controller",
                    "model": str((self.soma.epoch.get("spine") or {}).get("model_id") or "soma"),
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
                crafts=[],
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
    ) -> dict[str, Any]:
        """Ingest a verifier verdict, mine tension into the graph, update ledger, and emit SSE events."""
        passed_bool = bool(passed)
        ver = str(verifier or "cargo").strip() or "cargo"

        with self._lock:
            self.soma.reload()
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
            affected_nodes = self.miner.mine_verdict_into_graph(
                graph,
                prompt=prompt,
                error_log=error_log,
                passed=passed_bool,
                default_energy=default_energy,
            )

            if not passed_bool:
                topics = affected_nodes or [f"verdict:{turn_id or verdict_id}"]
                for nid in topics:
                    node = graph.nodes.get(nid)
                    energy = float(node["energy"]) if node is not None else float(default_energy)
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

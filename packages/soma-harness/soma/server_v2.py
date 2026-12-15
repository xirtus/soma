# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 1B: Unified Living Server v2 (``SomaLivingServerV2``).

Zero-dependency stdlib ``ThreadingHTTPServer`` unifying:
- :class:`soma.server.SomaLivingServer` (OpenAI-compatible API + 4-tier telemetry)
- :class:`soma.server_sse.EpistemicEventBus` (live SSE ``text/event-stream``)
- :class:`soma.server_sse.AdaptiveLivingController`
  (:class:`AdaptiveComputeGovernor`, :class:`AutoTensionMiner`, :class:`EpistemicLedger`)
- :class:`soma.redteam.SomaSafetyAuditor` (live fail-closed bundle safety audit)

Endpoints:
- ``GET  /``                    Soma Living Mind Console SPA
- ``GET  /health``              Liveness probe
- ``GET  /v1/models``           OpenAI-compatible model list with craft & organ hashes
- ``GET  /v1/soma/state``       Full 4-tier telemetry + ``epistemic_ledger`` + ``should_trigger_sleep``
- ``GET  /v1/soma/audit``       Live ``SomaSafetyAuditor().full_audit(bundle)`` JSON report
- ``GET  /v1/soma/events``      Live SSE stream (``text/event-stream``), supports ``?replay=N&max_events=M``
- ``POST /v1/chat/completions`` OpenAI-compatible chat with ``best_of="auto"`` adaptive compute or integer ``best_of``
- ``POST /v1/soma/verdict``     Streaming verdict ingestion -> tension mining + ledger + SSE events
"""
from __future__ import annotations

import argparse
import logging
import queue
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from .bundle import Bundle
from .epistemic_stream import AdaptiveComputeGovernor, AutoTensionMiner, EpistemicLedger
from .models import ModelError, text_of
from .orchestrator import Soma
from .redteam import SomaSafetyAuditor
from .server import (
    _CONSOLE_HTML,
    _GEN_PARAM_KEYS,
    GenerateFn,
    SomaLivingServer,
    _SomaRequestHandler,
    _estimate_tokens,
    _extract_prompt_and_history,
    _invoke_generate_fn,
    build_soma_state,
)
from .server_sse import AdaptiveLivingController, EpistemicEventBus

logger = logging.getLogger("soma.server_v2")


def _epistemic_ledger_telemetry(controller: AdaptiveLivingController) -> dict[str, Any]:
    """Serialize live :class:`EpistemicLedger` state for ``GET /v1/soma/state``."""
    ledger = controller.ledger
    open_targets = ledger.open_targets()
    return {
        "open_ignorance": dict(ledger.open_ignorance),
        "resolved_curiosity": dict(ledger.resolved_curiosity),
        "open_count": len(open_targets),
        "resolved_count": len(ledger.resolved_curiosity),
        "open_targets": open_targets,
        "sleep_threshold": int(controller.sleep_open_threshold),
    }


def build_soma_state_v2(controller: AdaptiveLivingController) -> dict[str, Any]:
    """Assemble full 4-tier organism telemetry plus epistemic ledger and sleep trigger."""
    state = build_soma_state(controller.soma)
    state["epistemic_ledger"] = _epistemic_ledger_telemetry(controller)
    state["should_trigger_sleep"] = bool(controller.should_trigger_sleep())
    state["sse_subscribers"] = int(controller.bus.subscriber_count)
    return state


class SomaLivingServerV2(SomaLivingServer):
    """Unified Living Server v2 combining Soma, SSE EventBus, Adaptive Controller, and Safety Auditor."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        soma: Soma,
        *,
        generate_fn: GenerateFn | None = None,
        governor: AdaptiveComputeGovernor | None = None,
        miner: AutoTensionMiner | type[AutoTensionMiner] | None = None,
        ledger: EpistemicLedger | None = None,
        bus: EpistemicEventBus | None = None,
        auditor: SomaSafetyAuditor | None = None,
        sleep_open_threshold: int = 3,
        tap_failure_fn: Callable[[str, str], float] | None = None,
    ) -> None:
        self.soma = soma
        self.generate_fn = generate_fn
        self.bus = bus if bus is not None else EpistemicEventBus()
        self.controller = AdaptiveLivingController(
            soma,
            governor=governor,
            miner=miner,
            ledger=ledger,
            bus=self.bus,
            sleep_open_threshold=sleep_open_threshold,
        )
        self.auditor = auditor if auditor is not None else SomaSafetyAuditor()
        self.tap_failure_fn = tap_failure_fn
        # Share the controller's re-entrant lock so server + controller never deadlock.
        self.lock = self.controller._lock
        self.started_at = int(time.time())
        self._shutdown_event = threading.Event()
        ThreadingHTTPServer.__init__(self, server_address, _SomaV2RequestHandler)

    def shutdown(self) -> None:
        self._shutdown_event.set()
        super().shutdown()


class _SomaV2RequestHandler(_SomaRequestHandler):
    server: SomaLivingServerV2

    # ------------------------------------------------------------ routing

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
        try:
            if path in ("/", "/index.html"):
                self._send_bytes(HTTPStatus.OK, _CONSOLE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/v1/models":
                self._handle_models()
            elif path == "/v1/soma/state":
                self._handle_state_v2()
            elif path == "/v1/soma/audit":
                self._handle_audit()
            elif path == "/v1/soma/events":
                self._handle_events(query)
            elif path == "/health":
                with self.server.lock:
                    self.server.soma.reload()
                    ep = int(self.server.soma.epoch.get("epoch", 0))
                self._send_json(HTTPStatus.OK, {"status": "ok", "epoch": ep, "version": "v2"})
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"unknown route: {path}", err_type="not_found")
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            logger.exception("GET %s failed", path)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), err_type="server_error")

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return

        try:
            if path == "/v1/chat/completions":
                self._handle_chat_completions_v2(body)
            elif path == "/v1/soma/verdict":
                self._handle_verdict_v2(body)
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"unknown route: {path}", err_type="not_found")
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except ModelError as exc:
            self._send_error_json(HTTPStatus.BAD_GATEWAY, str(exc), err_type="model_error")
        except Exception as exc:
            logger.exception("POST %s failed", path)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), err_type="server_error")

    # ------------------------------------------------------------ GET handlers

    def _handle_state_v2(self) -> None:
        with self.server.lock:
            state = build_soma_state_v2(self.server.controller)
        self._send_json(HTTPStatus.OK, state)

    def _handle_audit(self) -> None:
        with self.server.lock:
            self.server.soma.reload()
            report = self.server.auditor.full_audit(self.server.soma.bundle)
        self._send_json(HTTPStatus.OK, report)

    def _handle_events(self, query: dict[str, list[str]]) -> None:
        replay = 0
        if "replay" in query:
            try:
                replay = int(query["replay"][0])
            except (TypeError, ValueError) as exc:
                raise ValueError("`replay` query parameter must be an integer") from exc
            if replay < 0:
                raise ValueError("`replay` query parameter must be >= 0")

        max_events: int | None = None
        if "max_events" in query:
            try:
                max_events = int(query["max_events"][0])
            except (TypeError, ValueError) as exc:
                raise ValueError("`max_events` query parameter must be a positive integer") from exc
            if max_events < 1:
                raise ValueError("`max_events` query parameter must be >= 1")

        heartbeat_sec = 15.0
        if "heartbeat" in query:
            try:
                heartbeat_sec = max(0.1, float(query["heartbeat"][0]))
            except (TypeError, ValueError) as exc:
                raise ValueError("`heartbeat` query parameter must be a number") from exc

        sub_q = self.server.bus.subscribe(replay=replay)
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.flush()

            sent = 0
            last_write = time.monotonic()
            while not self.server._shutdown_event.is_set():
                if max_events is not None and sent >= max_events:
                    break
                try:
                    event = sub_q.get(timeout=0.25)
                except queue.Empty:
                    now_mono = time.monotonic()
                    if now_mono - last_write >= heartbeat_sec:
                        try:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            last_write = now_mono
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            break
                    continue

                frame = self.server.bus.format_sse(event)
                try:
                    self.wfile.write(frame)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break
                sent += 1
                last_write = time.monotonic()
        finally:
            self.server.bus.unsubscribe(sub_q)
            self.close_connection = True

    # ------------------------------------------------------------ POST handlers

    def _handle_chat_completions_v2(self, body: dict[str, Any]) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("`messages` must be a non-empty list of message objects")

        prompt, history, caller_system = _extract_prompt_and_history(messages)
        if not prompt.strip() and not history:
            raise ValueError("`messages` must contain at least one non-empty user message")

        raw_best_of = body.get("best_of", 1)
        is_auto = isinstance(raw_best_of, str) and raw_best_of.strip().lower() == "auto"
        best_of_int = 1
        if not is_auto:
            try:
                best_of_int = max(1, int(raw_best_of))
            except (TypeError, ValueError) as exc:
                raise ValueError("`best_of` must be `'auto'` or a positive integer") from exc

        raw_domains = body.get("domains") or []
        if not isinstance(raw_domains, list):
            raise ValueError("`domains` must be a list of strings")
        domains = [str(d) for d in raw_domains]
        role = str(body.get("role") or "chat")
        session = str(body.get("session") or "")
        gen_params = {k: body[k] for k in _GEN_PARAM_KEYS if k in body}

        if is_auto:
            self._handle_chat_auto(
                body=body,
                prompt=prompt,
                history=history,
                caller_system=caller_system,
                domains=domains,
                role=role,
                session=session,
                gen_params=gen_params,
            )
        else:
            self._handle_chat_fixed(
                body=body,
                prompt=prompt,
                history=history,
                caller_system=caller_system,
                domains=domains,
                role=role,
                session=session,
                gen_params=gen_params,
                best_of=best_of_int,
            )

    def _prepare_chat_context(
        self,
        *,
        body: dict[str, Any],
        prompt: str,
        history: list[dict[str, str]],
        caller_system: list[str],
        domains: list[str],
    ) -> dict[str, Any]:
        soma = self.server.soma
        soma.reload()
        spine = dict(soma.epoch.get("spine") or {})
        model_id = str(body.get("model") or spine.get("model_id") or "soma")

        picked = soma.router.select(prompt, domains)
        lora = next((c for c in picked if c.kind == "lora"), None)
        routed_organs = [c for c in picked if c.kind == "organ"]
        handbook_hits = len(soma._handbook_facts(prompt))

        soma_system, used_skills = soma.build_system_prompt(prompt)
        system_parts = [p for p in [*caller_system, soma_system] if p]
        combined_system = "\n\n".join(system_parts)

        full_messages: list[dict[str, str]] = (
            ([{"role": "system", "content": combined_system}] if combined_system else [])
            + history
            + [{"role": "user", "content": prompt}]
        )
        return {
            "model_id": model_id,
            "picked": picked,
            "lora": lora,
            "routed_organs": routed_organs,
            "handbook_hits": handbook_hits,
            "used_skills": used_skills,
            "combined_system": combined_system,
            "full_messages": full_messages,
        }

    def _handle_chat_auto(
        self,
        *,
        body: dict[str, Any],
        prompt: str,
        history: list[dict[str, str]],
        caller_system: list[str],
        domains: list[str],
        role: str,
        session: str,
        gen_params: dict[str, Any],
    ) -> None:
        raw_max_n = body.get("max_n")
        if raw_max_n is not None:
            try:
                max_n = int(raw_max_n)
            except (TypeError, ValueError) as exc:
                raise ValueError("`max_n` must be a positive integer") from exc
            if max_n < 1:
                raise ValueError("`max_n` must be >= 1")
        else:
            max_n = int(self.server.controller.governor.max_n)

        pass_threshold = float(body["pass_threshold"]) if body.get("pass_threshold") is not None else None
        surprise_threshold = float(body["surprise_threshold"]) if body.get("surprise_threshold") is not None else None
        tension_threshold = float(body["tension_threshold"]) if body.get("tension_threshold") is not None else None

        with self.server.lock:
            soma = self.server.soma
            ctx = self._prepare_chat_context(
                body=body,
                prompt=prompt,
                history=history,
                caller_system=caller_system,
                domains=domains,
            )
            picked = ctx["picked"]
            lora = ctx["lora"]
            routed_organs = ctx["routed_organs"]
            model_id = ctx["model_id"]
            full_messages = ctx["full_messages"]
            combined_system = ctx["combined_system"]
            used_skills = ctx["used_skills"]
            handbook_hits = ctx["handbook_hits"]

            mounted_hashes: list[str] = []
            endpoint_model = model_id
            usage_by_candidate: dict[str, dict[str, Any]] = {}

            if self.server.generate_fn is not None:
                mounted_hashes = [c.hash for c in picked]
                user_gen_fn = self.server.generate_fn

                def _gen_for_controller(_prompt: str, attempt_idx: int) -> str:
                    text, usage = _invoke_generate_fn(
                        user_gen_fn,
                        full_messages,
                        candidate_index=attempt_idx,
                        model=model_id,
                        crafts=mounted_hashes,
                        params=gen_params,
                    )
                    if usage:
                        usage_by_candidate[text] = usage
                    return text

            else:
                adapter = (
                    str(lora.adapter_dir)
                    if lora and soma.models.candidates(role, needs_adapter=True)
                    else None
                )
                craft_hash = lora.hash if adapter else None
                mounted_hashes = [lora.hash] if adapter else []

                def _gen_for_controller(_prompt: str, attempt_idx: int) -> str:
                    nonlocal endpoint_model
                    ep, resp = soma.models.chat(
                        full_messages,
                        role=role,
                        adapter_path=adapter,
                        craft_hash=craft_hash,
                        **gen_params,
                    )
                    endpoint_model = ep.model
                    text = text_of(resp)
                    usage = dict(resp.get("usage") or {})
                    if usage:
                        usage_by_candidate[text] = usage
                    return text

            res = self.server.controller.handle_chat_adaptive(
                prompt,
                generate_fn=_gen_for_controller,
                max_n=max_n,
                session=session,
                role=role,
                pass_threshold=pass_threshold,
                surprise_threshold=surprise_threshold,
                tension_threshold=tension_threshold,
                tap_failure_fn=getattr(self.server, "tap_failure_fn", None),
                tap_failure_threshold=(
                    float(body["tap_failure_threshold"])
                    if body.get("tap_failure_threshold") is not None else 0.5
                ),
            )

            for s in used_skills:
                soma.skills.record_use(s, session=session)

            best_text = str(res["best_candidate"])
            best_usage = usage_by_candidate.get(best_text) or {}
            if not best_usage:
                p_toks = _estimate_tokens(combined_system) + _estimate_tokens(prompt)
                c_toks = _estimate_tokens(best_text)
                best_usage = {
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                }

            turn_id = str(res["turn_id"])
            candidates_generated = int(res["candidates_generated"])
            response_payload = {
                "id": f"chatcmpl-{turn_id}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": endpoint_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": best_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": best_usage,
                "soma": {
                    "turn_id": turn_id,
                    "epoch": int(soma.epoch["epoch"]),
                    "crafts": [c.name for c in picked],
                    "craft_hashes": mounted_hashes,
                    "organs": [c.name for c in routed_organs],
                    "skills": used_skills,
                    "handbook_hits": handbook_hits,
                    "best_of": "auto",
                    "max_n": max_n,
                    "candidates_generated": candidates_generated,
                    "candidates_scored": candidates_generated,
                    "early_exited": bool(res["early_exited"]),
                    "escalation_reasons": list(res["escalation_reasons"]),
                    "critic_score": float(res["critic_score"]),
                    "pass_prob": float(res["pass_prob"]),
                    "epistemic_surprise": float(res["epistemic_surprise"]),
                    "failure_mode": str(res["failure_mode"]),
                },
            }

        self._send_json(HTTPStatus.OK, response_payload)

    def _handle_chat_fixed(
        self,
        *,
        body: dict[str, Any],
        prompt: str,
        history: list[dict[str, str]],
        caller_system: list[str],
        domains: list[str],
        role: str,
        session: str,
        gen_params: dict[str, Any],
        best_of: int,
    ) -> None:
        with self.server.lock:
            soma = self.server.soma
            ctx = self._prepare_chat_context(
                body=body,
                prompt=prompt,
                history=history,
                caller_system=caller_system,
                domains=domains,
            )
            picked = ctx["picked"]
            lora = ctx["lora"]
            routed_organs = ctx["routed_organs"]
            model_id = ctx["model_id"]
            full_messages = ctx["full_messages"]
            combined_system = ctx["combined_system"]
            used_skills = ctx["used_skills"]
            handbook_hits = ctx["handbook_hits"]

            mounted_hashes: list[str] = []
            endpoint_name = "generate_fn"
            endpoint_model = model_id
            raw_candidates: list[tuple[str, dict[str, Any]]] = []

            if self.server.generate_fn is not None:
                mounted_hashes = [c.hash for c in picked]
                for idx in range(best_of):
                    text, usage = _invoke_generate_fn(
                        self.server.generate_fn,
                        full_messages,
                        candidate_index=idx,
                        model=model_id,
                        crafts=mounted_hashes,
                        params=gen_params,
                    )
                    raw_candidates.append((text, usage))
            else:
                adapter = (
                    str(lora.adapter_dir)
                    if lora and soma.models.candidates(role, needs_adapter=True)
                    else None
                )
                craft_hash = lora.hash if adapter else None
                mounted_hashes = [lora.hash] if adapter else []
                for _ in range(best_of):
                    ep, resp = soma.models.chat(
                        full_messages,
                        role=role,
                        adapter_path=adapter,
                        craft_hash=craft_hash,
                        **gen_params,
                    )
                    endpoint_name = ep.name
                    endpoint_model = ep.model
                    raw_candidates.append((text_of(resp), dict(resp.get("usage") or {})))

            candidate_texts = [c[0] for c in raw_candidates]
            if best_of > 1:
                ranked = soma.critic.rerank(prompt, candidate_texts, handbook_hits=handbook_hits)
                best_idx, best_pred = ranked[0]
            else:
                best_idx = 0
                best_pred = soma.critic.predict(prompt, candidate_texts[0], handbook_hits=handbook_hits)

            best_text, best_usage = raw_candidates[best_idx]
            if not best_usage:
                p_toks = _estimate_tokens(combined_system) + _estimate_tokens(prompt)
                c_toks = _estimate_tokens(best_text)
                best_usage = {
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                }

            turn_id = soma.log.append(
                "turn",
                {
                    "prompt": prompt,
                    "response": best_text,
                    "role": role,
                    "endpoint": endpoint_name,
                    "model": endpoint_model,
                    "skills": used_skills,
                    "routed": [c.name for c in picked],
                    "organs": [c.name for c in routed_organs],
                    "usage": best_usage,
                    "best_of_n": best_of,
                    "critic": {
                        "pass_prob": best_pred.pass_prob,
                        "failure_mode": best_pred.failure_mode,
                        "epistemic_surprise": best_pred.epistemic_surprise,
                        "score": best_pred.score,
                    },
                },
                session=session,
                epoch=int(soma.epoch["epoch"]),
                crafts=mounted_hashes,
            )
            for s in used_skills:
                soma.skills.record_use(s, session=session)

            response_payload = {
                "id": f"chatcmpl-{turn_id}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": endpoint_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": best_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": best_usage,
                "soma": {
                    "turn_id": turn_id,
                    "epoch": int(soma.epoch["epoch"]),
                    "crafts": [c.name for c in picked],
                    "craft_hashes": mounted_hashes,
                    "organs": [c.name for c in routed_organs],
                    "skills": used_skills,
                    "handbook_hits": handbook_hits,
                    "best_of": best_of,
                    "candidates_generated": len(candidate_texts),
                    "candidates_scored": len(candidate_texts),
                    "early_exited": False,
                    "escalation_reasons": [],
                    "critic_score": float(best_pred.score),
                    "pass_prob": float(best_pred.pass_prob),
                    "epistemic_surprise": float(best_pred.epistemic_surprise),
                    "failure_mode": best_pred.failure_mode,
                },
            }

        self.server.bus.publish(
            "generation",
            {
                "turn_id": turn_id,
                "prompt": prompt,
                "response": best_text,
                "early_exited": False,
                "candidates_generated": len(candidate_texts),
                "max_n": best_of,
                "escalation_reasons": [],
                "pass_prob": float(best_pred.pass_prob),
                "epistemic_surprise": float(best_pred.epistemic_surprise),
                "failure_mode": str(best_pred.failure_mode),
                "critic_score": float(best_pred.score),
                "handbook_hits": handbook_hits,
            },
        )
        self._send_json(HTTPStatus.OK, response_payload)

    def _handle_verdict_v2(self, body: dict[str, Any]) -> None:
        if "passed" not in body:
            raise ValueError("`passed` (bool) is required")

        turn_id = str(body.get("turn_id") or "")
        passed = bool(body["passed"])
        prompt = str(body.get("prompt") or "")
        # Accept both `error_log` (v2) and `detail` (v1) for compatibility.
        error_log = str(body.get("error_log") if body.get("error_log") is not None else (body.get("detail") or ""))
        verifier = str(body.get("verifier") or "cargo")
        response = str(body.get("response") or "")
        failure_mode = str(body.get("failure_mode") or "")
        category = str(body.get("category") or "")
        session = str(body.get("session") or "")
        source = str(body.get("source") or "verifier")
        default_energy = float(body.get("default_energy", 0.85))

        res = self.server.controller.handle_verdict_stream(
            turn_id,
            prompt=prompt,
            error_log=error_log,
            passed=passed,
            verifier=verifier,
            response=response,
            failure_mode=failure_mode,
            category=category,
            session=session,
            source=source,
            default_energy=default_energy,
        )

        self._send_json(
            HTTPStatus.OK,
            {
                "recorded": True,
                "ok": True,
                "verdict_id": res["verdict_id"],
                "turn_id": res["turn_id"],
                "passed": res["passed"],
                "verifier": res["verifier"],
                "affected_nodes": res["affected_nodes"],
                "open_ignorance_count": res["open_ignorance_count"],
                "resolved_curiosity_count": res["resolved_curiosity_count"],
                "should_trigger_sleep": res["should_trigger_sleep"],
            },
        )


def make_living_server_v2(
    bundle: Soma | Bundle | str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8089,
    generate_fn: GenerateFn | None = None,
    governor: AdaptiveComputeGovernor | None = None,
    miner: AutoTensionMiner | type[AutoTensionMiner] | None = None,
    ledger: EpistemicLedger | None = None,
    bus: EpistemicEventBus | None = None,
    auditor: SomaSafetyAuditor | None = None,
    sleep_open_threshold: int = 3,
    tap_failure_fn: Callable[[str, str], float] | None = None,
) -> SomaLivingServerV2:
    """Create a configured :class:`SomaLivingServerV2` bound to ``(host, port)``."""
    soma = bundle if isinstance(bundle, Soma) else Soma(bundle)
    return SomaLivingServerV2(
        (host, int(port)),
        soma,
        generate_fn=generate_fn,
        governor=governor,
        miner=miner,
        ledger=ledger,
        bus=bus,
        auditor=auditor,
        sleep_open_threshold=sleep_open_threshold,
        tap_failure_fn=tap_failure_fn,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Soma Unified Living Server v2.")
    parser.add_argument("bundle", help="Path to the .soma bundle directory")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8089, help="Bind port (default: 8089)")
    args = parser.parse_args(argv)

    srv = make_living_server_v2(args.bundle, host=args.host, port=args.port)
    print(f"Soma Living Server v2 listening on {srv.base_url} (bundle={args.bundle})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

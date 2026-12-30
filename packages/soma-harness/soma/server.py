# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 6: Unified Living Server (``soma serve``).

Zero-dependency stdlib ``ThreadingHTTPServer`` exposing:
- ``GET  /``                    Live dark-mode Soma Living Mind Console SPA (all 4 tiers + interactive tester)
- ``GET  /v1/models``           OpenAI-compatible model list (spine + mounted craft hashes)
- ``GET  /v1/soma/state``       Live 4-tier organism telemetry JSON
- ``POST /v1/chat/completions`` OpenAI-compatible chat completions with Soma routing, handbooks,
                                Tier 3 plasticity, and Tier 1 WorldModelCritic best-of-N reranking
- ``POST /v1/soma/verdict``     Deterministic verdict ingestion -> Critic surprise + Tier 3 fast-weights
                                + ``surprise_replay.jsonl`` + optional ``RelationalGraph`` tension update
"""
from __future__ import annotations

import argparse
import copy
import hmac
import inspect
import ipaddress
import json
import logging
import math
import os
import threading
import time
import urllib.parse
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .bundle import Bundle
from .critic import CriticPrediction
from .models import ModelError, text_of
from .orchestrator import Soma
from .plasticity import NODE_KINDS

logger = logging.getLogger("soma.server")

GenerateFn = Callable[..., Any]

_GEN_PARAM_KEYS = frozenset({
    "temperature",
    "top_p",
    "max_tokens",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
})

MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_BEST_OF = 16
MAX_MESSAGES = 256
MAX_DOMAINS = 32
MAX_LIST_ITEMS = 16
_ALLOWED_ROLES = frozenset({"system", "developer", "user", "assistant", "tool", "function"})
_NUMERIC_GEN_PARAM_KEYS = ("temperature", "top_p", "presence_penalty", "frequency_penalty")
_GEN_PARAM_KEY_ORDER = tuple(sorted(_GEN_PARAM_KEYS))


class HttpRequestError(ValueError):
    """Validation error carrying the HTTP status that should be returned."""

    status: int = int(HTTPStatus.BAD_REQUEST)

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        if status is not None:
            self.status = int(status)


def reject_json_constant(value: str) -> Any:
    """Reject non-standard JSON constants such as NaN and Infinity."""
    raise ValueError(f"invalid JSON constant: {value}")


def parse_json_strict(raw: bytes | bytearray | str) -> Any:
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    return json.loads(text, parse_constant=reject_json_constant)


def require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise HttpRequestError(f"`{name}` must be a boolean")
    return value


def parse_bounded_int(
    value: Any,
    name: str,
    *,
    minimum: int = 1,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HttpRequestError(f"`{name}` must be an integer")
    if value < minimum:
        raise HttpRequestError(f"`{name}` must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise HttpRequestError(f"`{name}` must be <= {maximum}")
    return value


def parse_finite_float(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HttpRequestError(f"`{name}` must be a number")
    out = float(value)
    if not math.isfinite(out):
        raise HttpRequestError(f"`{name}` must be finite")
    if minimum is not None and out < minimum:
        raise HttpRequestError(f"`{name}` must be >= {minimum}")
    if maximum is not None and out > maximum:
        raise HttpRequestError(f"`{name}` must be <= {maximum}")
    return out


def optional_string(body: dict[str, Any], key: str, default: str = "") -> str:
    value = body.get(key)
    if value is None:
        return default
    if not isinstance(value, str):
        raise HttpRequestError(f"`{key}` must be a string")
    return value


def extract_gen_params(body: dict[str, Any]) -> dict[str, Any]:
    """Validate and extract supported generation parameters from a chat request."""
    params: dict[str, Any] = {}
    for key in _GEN_PARAM_KEY_ORDER:
        if key not in body:
            continue
        value = body[key]
        if key in _NUMERIC_GEN_PARAM_KEYS:
            params[key] = parse_finite_float(value, key)
        elif key == "max_tokens":
            params[key] = parse_bounded_int(value, "max_tokens", minimum=1, maximum=1_000_000)
        elif key == "seed":
            if isinstance(value, bool) or not isinstance(value, int):
                raise HttpRequestError("`seed` must be an integer")
            params[key] = value
        elif key == "stop":
            if isinstance(value, str):
                params[key] = value
            elif isinstance(value, list) and len(value) <= MAX_LIST_ITEMS and all(isinstance(v, str) for v in value):
                params[key] = list(value)
            else:
                raise HttpRequestError("`stop` must be a string or a short list of strings")
    return params


def validate_stream_flag(body: dict[str, Any]) -> None:
    """Reject unsupported ``stream=true`` requests explicitly instead of ignoring them."""
    if "stream" not in body:
        return
    stream = body["stream"]
    if not isinstance(stream, bool):
        raise HttpRequestError("`stream` must be a boolean")
    if stream:
        raise HttpRequestError("`stream=true` is not supported by this server; send `stream=false`")


def validate_adaptive_params(body: dict[str, Any]) -> None:
    """Validate optional adaptive-compute numeric chat parameters for every request path."""
    if body.get("max_n") is not None:
        parse_bounded_int(body["max_n"], "max_n", minimum=1, maximum=MAX_BEST_OF)
    for key, maximum in (
        ("pass_threshold", 1.0),
        ("surprise_threshold", None),
        ("tension_threshold", None),
    ):
        if body.get(key) is not None:
            parse_finite_float(body[key], key, minimum=0.0, maximum=maximum)


def validate_chat_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or not messages:
        raise HttpRequestError("`messages` must be a non-empty list of message objects")
    if len(messages) > MAX_MESSAGES:
        raise HttpRequestError(f"`messages` must contain at most {MAX_MESSAGES} messages")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise HttpRequestError(f"`messages[{idx}]` must be an object")
        role = msg.get("role")
        if not isinstance(role, str) or role not in _ALLOWED_ROLES:
            raise HttpRequestError(
                f"`messages[{idx}].role` must be one of: {', '.join(sorted(_ALLOWED_ROLES))}"
            )
        content = msg.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise HttpRequestError(f"`messages[{idx}].content` must be a string, list, or null")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    raise HttpRequestError(f"`messages[{idx}].content` parts must be objects")
        tool_calls = msg.get("tool_calls")
        if tool_calls is not None and not isinstance(tool_calls, list):
            raise HttpRequestError(f"`messages[{idx}].tool_calls` must be a list")
    return messages


def _is_loopback_host(host: str) -> bool:
    h = str(host or "").strip().strip("[]").lower()
    if not h:
        return False
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _invoke_generate_fn(
    generate_fn: GenerateFn,
    messages: list[dict[str, Any]],
    *,
    candidate_index: int,
    model: str,
    crafts: list[str],
    params: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Call a user-supplied ``generate_fn`` flexibly, returning ``(text, usage)``."""
    sig = inspect.signature(generate_fn)
    p_list = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in p_list)
    named = {
        p.name
        for p in p_list
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }

    kwargs: dict[str, Any] = {}
    optional_map = {
        "candidate_index": candidate_index,
        "index": candidate_index,
        "model": model,
        "crafts": crafts,
        "params": params,
    }
    if has_var_kw:
        kwargs.update(optional_map)
        kwargs.update(params)
    else:
        for k, v in optional_map.items():
            if k in named:
                kwargs[k] = v
        for k, v in params.items():
            if k in named and k not in kwargs:
                kwargs[k] = v

    positional_only_or_both = [
        p
        for p in p_list
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional_only_or_both) >= 2 and positional_only_or_both[1].name not in kwargs:
        res = generate_fn(messages, candidate_index, **kwargs)
    else:
        res = generate_fn(messages, **kwargs)

    if isinstance(res, dict):
        if "choices" in res:
            return text_of(res), dict(res.get("usage") or {})
        return str(res.get("content") or res.get("text") or ""), dict(res.get("usage") or {})
    return str(res), {}


def _normalize_chat_messages(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], list[str], int]:
    """Normalize OpenAI messages while preserving roles and tool-call metadata.

    Returns ``(prompt, non_system_messages, caller_system_parts, prompt_index)``.
    ``non_system_messages`` keeps every non-system message (including ``developer``,
    ``assistant`` tool calls, and trailing ``tool`` results) in its original order.
    """
    caller_system: list[str] = []
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, list):
            text = "\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        elif content is None:
            text = None
        else:
            text = str(content)

        if role in ("system", "developer"):
            if text and text.strip():
                caller_system.append(text.strip())
            if role == "system":
                continue

        entry = {k: v for k, v in msg.items() if k != "content"}
        entry["role"] = role
        if text is None and role == "assistant" and ("tool_calls" in msg or "function_call" in msg):
            entry["content"] = None
        else:
            entry["content"] = "" if text is None else text
        normalized.append(entry)

    if not normalized:
        return "", [], caller_system, -1

    prompt_idx = -1
    for i in range(len(normalized) - 1, -1, -1):
        if normalized[i]["role"] == "user":
            prompt_idx = i
            break
    if prompt_idx < 0:
        prompt_idx = len(normalized) - 1
    prompt = str(normalized[prompt_idx].get("content") or "")
    return prompt, normalized, caller_system, prompt_idx


def _extract_prompt_and_history(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Split OpenAI ``messages`` into ``(prompt, history, caller_system_parts)``.

    Trailing ``assistant``/``tool`` turns are retained in ``history`` along with
    ``tool_calls``/``tool_call_id``/``name`` metadata; only the final user message
    is separated out as the current prompt.
    """
    prompt, normalized, caller_system, prompt_idx = _normalize_chat_messages(messages)
    history = [m for i, m in enumerate(normalized) if i != prompt_idx]
    return prompt, history, caller_system


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _critic_telemetry(soma: Soma) -> dict[str, Any]:
    c = soma.critic
    obs = int(c.observations)
    passes = int(c.observed_passes)
    pass_rate = float(passes / obs) if obs > 0 else None
    brier_score = float(c.brier_sum / obs) if obs > 0 else None
    return {
        "architecture": "rsi-jepa-lite",
        "feat_dim": int(c.feat_dim),
        "latent_dim": int(c.latent_dim),
        "hidden_dim": int(c.hidden_dim),
        "observations": obs,
        "observed_passes": passes,
        "pass_rate": pass_rate,
        "mean_surprise": float(c.mean_surprise),
        "brier_score": brier_score,
        "calibration_samples": int(c.calibration_samples),
        "calibration_runs": int(c.calibration_runs),
        "latent_count": int(c.latent_count),
    }


_REPLAY_CACHE: dict[str, dict[str, Any]] = {}
_REPLAY_CACHE_LOCK = threading.Lock()
_REPLAY_CACHE_MAX = 16


def _empty_replay_summary() -> dict[str, Any]:
    return {"count": 0, "recent": [], "categories": []}


def _replay_summary(soma: Soma) -> dict[str, Any]:
    """Incrementally parse ``surprise_replay.jsonl`` keyed by file dev/inode/offset.

    Keeps only aggregate counts, per-category surprise sums, and a short recent
    window so every state poll/verdict does not re-read the whole history.
    """
    path = Path(getattr(soma.plasticity, "replay_path", Path(soma.bundle.root) / "plasticity" / "surprise_replay.jsonl"))
    try:
        key = str(path.resolve())
    except OSError:
        key = str(path)
    with _REPLAY_CACHE_LOCK:
        try:
            st = path.stat()
        except OSError:
            _REPLAY_CACHE.pop(key, None)
            return _empty_replay_summary()
        entry = _REPLAY_CACHE.get(key)
        if (
            entry is None
            or entry["dev"] != st.st_dev
            or entry["ino"] != st.st_ino
            or st.st_size < entry["offset"]
        ):
            entry = {
                "dev": st.st_dev,
                "ino": st.st_ino,
                "offset": 0,
                "count": 0,
                "recent": deque(maxlen=32),
                "cat_sum": {},
            }
            if len(_REPLAY_CACHE) >= _REPLAY_CACHE_MAX and key not in _REPLAY_CACHE:
                _REPLAY_CACHE.pop(next(iter(_REPLAY_CACHE)))
            _REPLAY_CACHE[key] = entry
        if st.st_size > entry["offset"]:
            try:
                with open(path, "rb") as f:
                    f.seek(entry["offset"])
                    data = f.read()
            except OSError:
                data = b""
            start = 0
            consumed = 0
            while True:
                idx = data.find(b"\n", start)
                if idx < 0:
                    break
                line = data[start:idx].strip()
                start = idx + 1
                consumed = start
                if not line:
                    continue
                try:
                    rec = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if not isinstance(rec, dict):
                    continue
                cat = str(rec.get("category") or "uncategorized")
                try:
                    surprise = float(rec.get("surprise", 0.0))
                except (TypeError, ValueError):
                    surprise = 0.0
                if not math.isfinite(surprise) or surprise < 0.0:
                    continue
                entry["count"] += 1
                entry["recent"].append(rec)
                entry["cat_sum"][cat] = entry["cat_sum"].get(cat, 0.0) + surprise
            entry["offset"] += consumed
        categories = sorted(entry["cat_sum"].items(), key=lambda item: (-item[1], item[0]))
        return {
            "count": int(entry["count"]),
            "recent": [copy.deepcopy(r) for r in list(entry["recent"])],
            "categories": [(cat, float(score)) for cat, score in categories],
        }


def _plasticity_telemetry(soma: Soma) -> dict[str, Any]:
    p = soma.plasticity
    pad = p.scratchpad
    summary = _replay_summary(soma)
    replay = summary["recent"]
    lessons = [
        {
            "lesson": str(n.get("lesson", "")),
            "context": str(n.get("context", ""))[:160],
            "surprise": float(n.get("surprise", 0.0)),
            "ts": str(n.get("ts", "")),
            "updates": int(n.get("updates", 1)),
        }
        for n in pad.notes
    ]
    return {
        "dim": int(pad.dim),
        "surprise_threshold": float(p.surprise_threshold),
        "fast_weight_norm": float(np.linalg.norm(pad.M)),
        "momentum_norm": float(np.linalg.norm(pad.S)),
        "lesson_count": len(lessons),
        "lessons": lessons[-20:],
        "replay_count": summary["count"],
        "recent_replay": [
            {
                "id": r.get("id", ""),
                "ts": r.get("ts", ""),
                "passed": bool(r.get("passed", False)),
                "surprise": float(r.get("surprise", 0.0)),
                "category": str(r.get("category", "uncategorized")),
                "failure_mode": str(r.get("failure_mode", "")),
                "lesson": str(r.get("lesson", "")),
            }
            for r in replay[-15:]
        ],
    }


def _relational_graph_telemetry(soma: Soma) -> dict[str, Any]:
    g = soma.plasticity.graph
    high_tension = g.high_tension_subgraph(max_nodes=12)
    return {
        "node_count": len(g.nodes),
        "edge_count": len(g.edges),
        "high_tension": high_tension,
    }


def _curiosity_telemetry(soma: Soma) -> list[dict[str, Any]]:
    summary = _replay_summary(soma)
    return [
        {"category": cat, "surprise_mass": float(score)}
        for cat, score in summary["categories"]
    ]


def build_soma_state(soma: Soma) -> dict[str, Any]:
    """Assemble live 4-tier organism telemetry for ``GET /v1/soma/state``."""
    soma.reload()
    manifest = soma.bundle.manifest()
    epoch = soma.epoch
    spine = dict(epoch.get("spine") or {})

    crafts_info = [
        {
            "name": c.name,
            "version": c.version,
            "kind": c.kind,
            "mount": c.mount,
            "hash": c.hash,
            "router": dict(c.doc.get("router") or {}),
        }
        for c in soma.crafts
    ]
    organs_info = [c for c in crafts_info if c["kind"] == "organ"]
    handbooks_info = [
        {
            "name": hb.name,
            "tables": sorted(hb.tables.keys()),
            "texts": sorted(hb.texts.keys()),
            "table_count": len(hb.tables),
            "text_count": len(hb.texts),
        }
        for hb in soma.handbooks
    ]

    return {
        "bundle": {
            "name": str(manifest.get("bundle") or manifest.get("name") or soma.bundle.root.name),
            "root": str(soma.bundle.root),
            "active_epoch_hash": str(manifest.get("active_epoch_hash") or ""),
        },
        "epoch": {
            "epoch": int(epoch.get("epoch", 0)),
            "reason": str(epoch.get("reason") or ""),
            "created_at": str(epoch.get("created_at") or ""),
            "hash": str(manifest.get("active_epoch_hash") or ""),
        },
        "spine": spine,
        "crafts": crafts_info,
        "organs": organs_info,
        "handbooks": handbooks_info,
        "critic": _critic_telemetry(soma),
        "plasticity": _plasticity_telemetry(soma),
        "relational_graph": _relational_graph_telemetry(soma),
        "curiosity_priorities": _curiosity_telemetry(soma),
    }


_CONSOLE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Soma Living Mind Console</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #121826;
    --panel-2: #182033;
    --border: #25304a;
    --text: #e5edf8;
    --muted: #8fa1c2;
    --accent: #6ee7b7;
    --accent-2: #60a5fa;
    --warn: #fbbf24;
    --danger: #f87171;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 20px;
    background: radial-gradient(circle at top right, #151e34 0%, var(--bg) 55%);
    color: var(--text); font-family: var(--sans); font-size: 14px; line-height: 1.5;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 18px;
  }
  .title { display: flex; align-items: center; gap: 10px; }
  .pulse {
    width: 10px; height: 10px; border-radius: 50%; background: var(--accent);
    box-shadow: 0 0 12px var(--accent);
  }
  h1 { margin: 0; font-size: 18px; letter-spacing: 0.02em; }
  .subtitle { color: var(--muted); font-size: 12px; font-family: var(--mono); }
  .toolbar { display: flex; gap: 8px; align-items: center; }
  button {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 13px;
  }
  button:hover { border-color: var(--accent-2); }
  button.primary { background: #1e3a5f; border-color: var(--accent-2); color: #dbeafe; }
  button.pass { background: #12362a; border-color: var(--accent); color: var(--accent); }
  button.fail { background: #3f181c; border-color: var(--danger); color: var(--danger); }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
    gap: 14px; margin-bottom: 18px;
  }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; display: flex; flex-direction: column; gap: 10px;
  }
  .card h2 {
    margin: 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--accent-2); display: flex; justify-content: space-between; align-items: center;
  }
  .badge {
    font-family: var(--mono); font-size: 11px; padding: 2px 7px; border-radius: 999px;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--muted);
  }
  .kv { display: grid; grid-template-columns: 1fr auto; gap: 4px 10px; font-family: var(--mono); font-size: 12px; }
  .kv .k { color: var(--muted); }
  .kv .v { color: var(--text); text-align: right; word-break: break-all; }
  .list { display: flex; flex-direction: column; gap: 6px; max-height: 200px; overflow-y: auto; }
  .item {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 6px;
    padding: 7px 9px; font-size: 12px;
  }
  .item .meta { color: var(--muted); font-family: var(--mono); font-size: 11px; }
  .bar-wrap { height: 5px; background: #0e1422; border-radius: 4px; overflow: hidden; margin-top: 4px; }
  .bar { height: 100%; background: linear-gradient(90deg, var(--accent-2), var(--accent)); }
  .bar.tension { background: linear-gradient(90deg, var(--warn), var(--danger)); }
  .tester {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px; display: grid; grid-template-columns: 1fr 1fr; gap: 16px;
  }
  @media (max-width: 860px) { .tester { grid-template-columns: 1fr; } }
  textarea, input, select {
    width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px 10px; font-family: var(--mono); font-size: 12px;
  }
  textarea { min-height: 92px; resize: vertical; }
  .row { display: flex; gap: 8px; align-items: center; margin-top: 8px; flex-wrap: wrap; }
  .row > * { flex: 1; min-width: 110px; }
  pre {
    margin: 0; background: var(--bg); border: 1px solid var(--border); border-radius: 6px;
    padding: 10px; font-family: var(--mono); font-size: 12px; white-space: pre-wrap;
    max-height: 220px; overflow-y: auto;
  }
  .empty { color: var(--muted); font-style: italic; font-size: 12px; }
</style>
</head>
<body>
<header>
  <div class="title">
    <span class="pulse"></span>
    <div>
      <h1>Soma Living Mind Console</h1>
      <div class="subtitle" id="hdr-sub">Connecting to /v1/soma/state...</div>
    </div>
  </div>
  <div class="toolbar">
    <span class="badge" id="hdr-updated">--</span>
    <button onclick="refreshState()">Refresh</button>
  </div>
</header>

<section class="grid">
  <div class="card">
    <h2>Tier 0 · Spine &amp; Epoch <span class="badge" id="epoch-badge">epoch 0</span></h2>
    <div class="kv" id="tier0-kv"></div>
  </div>

  <div class="card">
    <h2>Tier 1 · World-Model Critic <span class="badge" id="critic-badge">obs 0</span></h2>
    <div class="kv" id="tier1-kv"></div>
  </div>

  <div class="card">
    <h2>Tier 2 · Crafts, Organs &amp; Handbooks <span class="badge" id="tier2-badge">0</span></h2>
    <div class="list" id="tier2-list"></div>
  </div>

  <div class="card">
    <h2>Tier 3 · Fast-Weight Lessons <span class="badge" id="fw-badge">0</span></h2>
    <div class="kv" id="fw-kv"></div>
    <div class="list" id="fw-list"></div>
  </div>

  <div class="card">
    <h2>Tier 3 · Relational Tension Graph <span class="badge" id="rg-badge">0 nodes</span></h2>
    <div class="list" id="rg-list"></div>
  </div>

  <div class="card">
    <h2>Curiosity Priorities <span class="badge" id="cur-badge">0</span></h2>
    <div class="list" id="cur-list"></div>
  </div>
</section>

<section class="tester">
  <div>
    <h2 style="margin:0 0 8px;font-size:13px;text-transform:uppercase;letter-spacing:0.08em;color:var(--accent-2)">
      Interactive Chat Completions
    </h2>
    <textarea id="chat-prompt" placeholder="Ask the living organism..."></textarea>
    <div class="row">
      <select id="chat-bestof">
        <option value="1">best_of = 1</option>
        <option value="3" selected>best_of = 3 (Critic rerank)</option>
        <option value="5">best_of = 5 (Critic rerank)</option>
      </select>
      <input id="chat-domains" placeholder="domains (comma-sep, e.g. rust)">
      <button class="primary" onclick="sendChat()">Send Turn</button>
    </div>
    <div style="margin-top:10px">
      <div class="subtitle" style="margin-bottom:4px">Assistant Reply</div>
      <pre id="chat-reply">(no turn yet)</pre>
    </div>
    <div style="margin-top:8px">
      <div class="subtitle" style="margin-bottom:4px">Soma Turn Metadata</div>
      <pre id="chat-meta">{}</pre>
    </div>
  </div>

  <div>
    <h2 style="margin:0 0 8px;font-size:13px;text-transform:uppercase;letter-spacing:0.08em;color:var(--accent-2)">
      Deterministic Verdict Tester
    </h2>
    <div class="row">
      <input id="v-turn" placeholder="turn_id (auto-filled from chat)">
      <input id="v-cat" placeholder="category (e.g. rust_lifetimes)">
    </div>
    <div class="row">
      <select id="v-fm">
        <option value="">failure_mode (optional)</option>
        <option value="clean">clean</option>
        <option value="compile_error">compile_error</option>
        <option value="test_failed">test_failed</option>
        <option value="timeout">timeout</option>
        <option value="invariant_violation">invariant_violation</option>
      </select>
      <input id="v-node" placeholder="graph node_id (optional)">
    </div>
    <div class="row">
      <input id="v-detail" placeholder="verifier detail / lesson note">
    </div>
    <div class="row">
      <button class="pass" onclick="sendVerdict(true)">Record PASS</button>
      <button class="fail" onclick="sendVerdict(false)">Record FAIL</button>
    </div>
    <div style="margin-top:10px">
      <div class="subtitle" style="margin-bottom:4px">Verdict State Delta</div>
      <pre id="verdict-out">{}</pre>
    </div>
  </div>
</section>

<script>
const $ = id => document.getElementById(id);
const SOMA_TOKEN = new URLSearchParams(location.search).get("token") || localStorage.getItem("soma_token") || "";
const somaHeaders = extra => { const h = Object.assign({}, extra || {}); if (SOMA_TOKEN) h.Authorization = "Bearer " + SOMA_TOKEN; return h; };
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt = (v, d=3) => (v === null || v === undefined || Number.isNaN(v)) ? "--" : Number(v).toFixed(d);

function renderKV(el, pairs) {
  el.innerHTML = pairs.map(([k, v]) => `<div class="k">${esc(k)}</div><div class="v">${esc(v)}</div>`).join("");
}

function renderState(s) {
  $("hdr-sub").textContent = `${s.bundle.name} · ${s.spine.model_id || "unknown"} · epoch ${s.epoch.epoch}`;
  $("hdr-updated").textContent = new Date().toLocaleTimeString();
  $("epoch-badge").textContent = `epoch ${s.epoch.epoch}`;

  renderKV($("tier0-kv"), [
    ["bundle", s.bundle.name],
    ["spine", s.spine.model_id || "--"],
    ["quant", s.spine.quantization || "--"],
    ["epoch_hash", (s.epoch.hash || "").slice(0, 16)],
    ["reason", s.epoch.reason || "--"],
  ]);

  const c = s.critic;
  $("critic-badge").textContent = `obs ${c.observations}`;
  renderKV($("tier1-kv"), [
    ["observations", c.observations],
    ["pass_rate", c.pass_rate === null ? "--" : fmt(c.pass_rate, 3)],
    ["mean_surprise", fmt(c.mean_surprise, 4)],
    ["brier_score", c.brier_score === null ? "--" : fmt(c.brier_score, 4)],
    ["calibration_runs", `${c.calibration_runs} (${c.calibration_samples} ex)`],
    ["latent_count", c.latent_count],
  ]);

  const t2Total = s.crafts.length + s.handbooks.length;
  $("tier2-badge").textContent = `${s.crafts.length}c / ${s.organs.length}o / ${s.handbooks.length}h`;
  const t2Items = [];
  for (const cr of s.crafts) {
    t2Items.push(`<div class="item"><strong>${esc(cr.name)}</strong> <span class="badge">${esc(cr.kind)}</span> <span class="badge">${esc(cr.mount)}</span><div class="meta">v${esc(cr.version)} · ${esc(cr.hash.slice(0, 16))}</div></div>`);
  }
  for (const hb of s.handbooks) {
    t2Items.push(`<div class="item"><strong>${esc(hb.name)}</strong> <span class="badge">handbook</span><div class="meta">${hb.table_count} tables · ${hb.text_count} texts</div></div>`);
  }
  $("tier2-list").innerHTML = t2Items.length ? t2Items.join("") : `<div class="empty">No crafts, organs, or handbooks mounted.</div>`;

  const p = s.plasticity;
  $("fw-badge").textContent = `${p.lesson_count} lessons · ${p.replay_count} replay`;
  renderKV($("fw-kv"), [
    ["||M||_F", fmt(p.fast_weight_norm, 4)],
    ["||S||_F", fmt(p.momentum_norm, 4)],
    ["threshold", fmt(p.surprise_threshold, 2)],
  ]);
  $("fw-list").innerHTML = p.lessons.length
    ? p.lessons.slice().reverse().map(n => `<div class="item">${esc(n.lesson)}<div class="meta">surprise=${fmt(n.surprise, 3)} · updates=${n.updates}</div></div>`).join("")
    : `<div class="empty">No fast-weight lessons yet.</div>`;

  const rg = s.relational_graph;
  $("rg-badge").textContent = `${rg.node_count} nodes · ${rg.edge_count} edges`;
  const hNodes = (rg.high_tension && rg.high_tension.nodes) || [];
  $("rg-list").innerHTML = hNodes.length
    ? hNodes.map(n => `<div class="item"><strong>${esc(n.id)}</strong> <span class="badge">${esc(n.kind)}</span><div class="meta">energy=${fmt(n.energy, 2)} · ${esc(n.label)}</div><div class="bar-wrap"><div class="bar tension" style="width:${Math.min(100, Math.round(n.energy * 100))}%"></div></div></div>`).join("")
    : `<div class="empty">No high-tension nodes.</div>`;

  const cur = s.curiosity_priorities || [];
  $("cur-badge").textContent = `${cur.length} cats`;
  const maxMass = cur.length ? Math.max(...cur.map(x => x.surprise_mass), 1e-6) : 1;
  $("cur-list").innerHTML = cur.length
    ? cur.map(x => `<div class="item"><strong>${esc(x.category)}</strong><div class="meta">surprise_mass=${fmt(x.surprise_mass, 3)}</div><div class="bar-wrap"><div class="bar" style="width:${Math.round((x.surprise_mass / maxMass) * 100)}%"></div></div></div>`).join("")
    : `<div class="empty">No curiosity priorities recorded yet.</div>`;
}

async function refreshState() {
  try {
    const r = await fetch("/v1/soma/state", {headers: somaHeaders()});
    const data = await r.json();
    renderState(data);
  } catch (e) {
    $("hdr-sub").textContent = "Error: " + e.message;
  }
}

async function sendChat() {
  const prompt = $("chat-prompt").value.trim();
  if (!prompt) return;
  const best_of = parseInt($("chat-bestof").value, 10) || 1;
  const domains = $("chat-domains").value.split(",").map(x => x.trim()).filter(Boolean);
  $("chat-reply").textContent = "Generating...";
  const r = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: somaHeaders({"Content-Type": "application/json"}),
    body: JSON.stringify({messages: [{role: "user", content: prompt}], best_of, domains}),
  });
  const data = await r.json();
  if (!r.ok) {
    $("chat-reply").textContent = JSON.stringify(data, null, 2);
    return;
  }
  $("chat-reply").textContent = data.choices[0].message.content;
  $("chat-meta").textContent = JSON.stringify(data.soma, null, 2);
  if (data.soma && data.soma.turn_id) $("v-turn").value = data.soma.turn_id;
  refreshState();
}

async function sendVerdict(passed) {
  const payload = {
    turn_id: $("v-turn").value.trim(),
    passed,
    verifier: "console",
    category: $("v-cat").value.trim(),
    failure_mode: $("v-fm").value,
    detail: $("v-detail").value.trim(),
  };
  const nodeId = $("v-node").value.trim();
  if (nodeId) payload.node_id = nodeId;
  const r = await fetch("/v1/soma/verdict", {
    method: "POST",
    headers: somaHeaders({"Content-Type": "application/json"}),
    body: JSON.stringify(payload),
  });
  const data = await r.json();
  $("verdict-out").textContent = JSON.stringify(data, null, 2);
  refreshState();
}

refreshState();
setInterval(refreshState, 5000);
</script>
</body>
</html>
"""


class SomaLivingServer(ThreadingHTTPServer):
    """Zero-dependency multi-threaded HTTP server hosting a live Soma organism."""

    allow_reuse_address = True
    daemon_threads = True

    def _configure_access(self, server_address: tuple[str, int], api_token: str | None) -> None:
        bind_host = str(server_address[0] or "")
        self.bind_host = bind_host
        token = api_token
        if token is None:
            token = (
                os.environ.get("SOMA_SERVER_TOKEN")
                or os.environ.get("SOMA_LIVING_TOKEN")
                or os.environ.get("SOMA_API_TOKEN")
                or ""
            )
        self.api_token: str | None = str(token).strip() or None
        if self.api_token is None and not _is_loopback_host(bind_host):
            raise ValueError(
                "refusing to bind a non-loopback host without an API token; "
                "set SOMA_SERVER_TOKEN or pass api_token"
            )

    def __init__(
        self,
        server_address: tuple[str, int],
        soma: Soma,
        *,
        generate_fn: GenerateFn | None = None,
        api_token: str | None = None,
    ) -> None:
        self.soma = soma
        self.generate_fn = generate_fn
        self.lock = threading.RLock()
        self.started_at = int(time.time())
        self._configure_access(server_address, api_token)
        super().__init__(server_address, _SomaRequestHandler)

    @property
    def base_url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"


class _SomaRequestHandler(BaseHTTPRequestHandler):
    server: SomaLivingServer

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("%s - " + format, self.address_string(), *args)

    # ------------------------------------------------------------ helpers

    def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        origin = self.headers.get("Origin")
        if origin and self._origin_allowed(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Soma-Token")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _origin_allowed(self, origin: str) -> bool:
        try:
            parsed = urllib.parse.urlsplit(origin)
        except ValueError:
            return False
        if parsed.scheme not in ("http", "https"):
            return False
        host = (parsed.hostname or "").lower()
        if not host:
            return False
        bind_host = str(getattr(self.server, "bind_host", "") or "").lower().strip("[]")
        if not _is_loopback_host(host) and host != bind_host:
            return False
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            server_port = int(self.server.server_address[1])
        except (IndexError, TypeError, ValueError):
            return False
        return port == server_port

    def _authorize_request(self) -> bool:
        server = self.server
        api_token = getattr(server, "api_token", None)
        if api_token:
            header = self.headers.get("Authorization", "")
            supplied = ""
            if header.lower().startswith("bearer "):
                supplied = header[7:].strip()
            if not supplied:
                supplied = self.headers.get("X-Soma-Token", "").strip()
            if not supplied:
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                supplied = (query.get("token") or [""])[0].strip()
            if not supplied or not hmac.compare_digest(supplied.encode("utf-8"), api_token.encode("utf-8")):
                self._send_error_json(
                    HTTPStatus.UNAUTHORIZED,
                    "missing or invalid API token",
                    err_type="authentication_error",
                )
                return False
        else:
            peer = self.client_address[0] if self.client_address else ""
            if not _is_loopback_host(peer):
                self._send_error_json(
                    HTTPStatus.FORBIDDEN,
                    "non-loopback clients require an API token",
                    err_type="permission_error",
                )
                return False
            host_header = self.headers.get("Host", "")
            host_name = urllib.parse.urlsplit(f"//{host_header}").hostname or ""
            bind_host = str(getattr(server, "bind_host", "") or "")
            if host_name and not _is_loopback_host(host_name) and host_name.lower() != bind_host.lower().strip("[]"):
                self._send_error_json(
                    HTTPStatus.FORBIDDEN,
                    "invalid Host header",
                    err_type="permission_error",
                )
                return False
        origin = self.headers.get("Origin") or self.headers.get("Referer")
        if origin and not self._origin_allowed(origin):
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "cross-origin requests are not allowed",
                err_type="permission_error",
            )
            return False
        return True

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, raw, "application/json; charset=utf-8")

    def _send_error_json(self, status: int, message: str, *, err_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": err_type}})

    def _read_json_body(self) -> dict[str, Any]:
        if self.headers.get("Transfer-Encoding"):
            raise HttpRequestError("Transfer-Encoding is not supported; send Content-Length")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise HttpRequestError("Content-Length header is required")
        try:
            length = int(raw_length)
        except (TypeError, ValueError) as exc:
            raise HttpRequestError("invalid Content-Length header") from exc
        if length < 0:
            raise HttpRequestError("Content-Length must be >= 0")
        if length > MAX_BODY_BYTES:
            raise HttpRequestError(
                f"request body exceeds the {MAX_BODY_BYTES // (1024 * 1024)} MiB limit",
                status=413,
            )
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = parse_json_strict(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise HttpRequestError(f"malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise HttpRequestError("JSON body must be an object")
        return parsed

    # ------------------------------------------------------------ routing

    def do_OPTIONS(self) -> None:
        origin = self.headers.get("Origin")
        if origin and not self._origin_allowed(origin):
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "cross-origin requests are not allowed",
                err_type="permission_error",
            )
            return
        self._send_bytes(HTTPStatus.NO_CONTENT, b"", "text/plain; charset=utf-8")

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if not self._authorize_request():
            return
        try:
            if path in ("/", "/index.html"):
                self._send_bytes(HTTPStatus.OK, _CONSOLE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/v1/models":
                self._handle_models()
            elif path == "/v1/soma/state":
                self._handle_state()
            elif path == "/health":
                with self.server.lock:
                    self.server.soma.reload()
                    ep = int(self.server.soma.epoch.get("epoch", 0))
                self._send_json(HTTPStatus.OK, {"status": "ok", "epoch": ep})
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"unknown route: {path}", err_type="not_found")
        except Exception as exc:
            logger.exception("GET %s failed", path)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), err_type="server_error")

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if not self._authorize_request():
            return
        try:
            body = self._read_json_body()
        except HttpRequestError as exc:
            self._send_error_json(exc.status, str(exc))
            return
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return

        try:
            if path == "/v1/chat/completions":
                self._handle_chat_completions(body)
            elif path == "/v1/soma/verdict":
                self._handle_verdict(body)
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"unknown route: {path}", err_type="not_found")
        except HttpRequestError as exc:
            self._send_error_json(exc.status, str(exc))
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except ModelError as exc:
            self._send_error_json(HTTPStatus.BAD_GATEWAY, str(exc), err_type="model_error")
        except Exception as exc:
            logger.exception("POST %s failed", path)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), err_type="server_error")

    # ------------------------------------------------------------ handlers

    def _handle_models(self) -> None:
        with self.server.lock:
            soma = self.server.soma
            soma.reload()
            manifest = soma.bundle.manifest()
            spine = dict(soma.epoch.get("spine") or {})
            bundle_name = str(manifest.get("bundle") or manifest.get("name") or soma.bundle.root.name)
            model_id = str(spine.get("model_id") or bundle_name or "soma")
            craft_hashes = [c.hash for c in soma.crafts]
            organ_hashes = [c.hash for c in soma.mounted_organs()]
            payload = {
                "object": "list",
                "data": [
                    {
                        "id": model_id,
                        "object": "model",
                        "created": self.server.started_at,
                        "owned_by": "soma",
                        "bundle": bundle_name,
                        "epoch": int(soma.epoch.get("epoch", 0)),
                        "spine": spine,
                        "crafts": craft_hashes,
                        "organs": organ_hashes,
                    }
                ],
            }
        self._send_json(HTTPStatus.OK, payload)

    def _handle_state(self) -> None:
        with self.server.lock:
            state = build_soma_state(self.server.soma)
        self._send_json(HTTPStatus.OK, state)

    def _handle_chat_completions(self, body: dict[str, Any]) -> None:
        messages = validate_chat_messages(body.get("messages"))
        validate_stream_flag(body)
        validate_adaptive_params(body)

        prompt, normalized_messages, caller_system, _ = _normalize_chat_messages(messages)
        if not prompt.strip() and not any(str(m.get("content") or "").strip() for m in normalized_messages):
            raise HttpRequestError("`messages` must contain at least one non-empty user message")

        best_of = parse_bounded_int(body.get("best_of", 1), "best_of", minimum=1, maximum=MAX_BEST_OF)

        raw_domains = body.get("domains", [])
        if raw_domains is None:
            raw_domains = []
        if not isinstance(raw_domains, list) or len(raw_domains) > MAX_DOMAINS:
            raise HttpRequestError("`domains` must be a list of at most 32 strings")
        if any(not isinstance(d, str) for d in raw_domains):
            raise HttpRequestError("`domains` must be a list of strings")
        domains = list(raw_domains)
        role = optional_string(body, "role", "chat") or "chat"
        session = optional_string(body, "session")
        model_override = optional_string(body, "model")
        gen_params = extract_gen_params(body)

        with self.server.lock:
            soma = self.server.soma
            soma.reload()
            spine = dict(soma.epoch.get("spine") or {})
            model_id = str(model_override or spine.get("model_id") or "soma")

            picked = soma.router.select(prompt, domains)
            lora = next((c for c in picked if c.kind == "lora"), None)
            routed_organs = [c for c in picked if c.kind == "organ"]
            handbook_hits = len(soma._handbook_facts(prompt))

            soma_system, used_skills = soma.build_system_prompt(prompt)
            system_parts = [p for p in [*caller_system, soma_system] if p]
            combined_system = "\n\n".join(system_parts)

            full_messages: list[dict[str, Any]] = (
                ([{"role": "system", "content": combined_system}] if combined_system else [])
                + normalized_messages
            )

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
                    "organs": [],
                    "organs_routed": [c.name for c in routed_organs],
                    "organs_executed": [],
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
                    "organs_routed": [c.name for c in routed_organs],
                    "organs_executed": [],
                    "skills": used_skills,
                    "handbook_hits": handbook_hits,
                    "best_of": best_of,
                    "candidates_scored": len(candidate_texts),
                    "critic_score": float(best_pred.score),
                    "pass_prob": float(best_pred.pass_prob),
                    "epistemic_surprise": float(best_pred.epistemic_surprise),
                    "failure_mode": best_pred.failure_mode,
                },
            }

        self._send_json(HTTPStatus.OK, response_payload)

    def _handle_verdict(self, body: dict[str, Any]) -> None:
        if "passed" not in body:
            raise HttpRequestError("`passed` (bool) is required")
        passed = require_bool(body["passed"], "passed")
        turn_id = optional_string(body, "turn_id")
        verifier = optional_string(body, "verifier")
        detail = optional_string(body, "detail")
        failure_mode = optional_string(body, "failure_mode")
        category = optional_string(body, "category")
        session = optional_string(body, "session")
        prompt = optional_string(body, "prompt")
        response = optional_string(body, "response")

        node_id = optional_string(body, "node_id").strip()
        node_kind = optional_string(body, "node_kind", "entity") or "entity"
        if node_kind not in NODE_KINDS:
            node_kind = "entity"
        node_label = optional_string(body, "node_label") or node_id
        node_energy = 0.9
        if "node_energy" in body and body["node_energy"] is not None:
            node_energy = parse_finite_float(
                body["node_energy"], "node_energy", minimum=0.0, maximum=1.0
            )
        if node_id and not passed and node_energy <= 0.0:
            node_energy = 0.9

        with self.server.lock:
            soma = self.server.soma
            soma.reload()

            before_lessons = len(soma.plasticity.scratchpad.notes)
            before_replay = _replay_summary(soma)["count"]
            before_obs = int(soma.critic.observations)

            verdict_id = soma.record_verdict(
                turn_id,
                passed,
                verifier=verifier,
                detail=detail,
                session=session,
                prompt=prompt,
                response=response,
                failure_mode=failure_mode,
                category=category,
            )

            graph_touched = False
            if node_id:
                if passed:
                    soma.plasticity.graph.resolve_node(node_id)
                else:
                    soma.plasticity.graph.upsert_node(
                        node_id,
                        node_kind,
                        label=node_label,
                        energy=node_energy,
                        attrs={"turn_id": turn_id, "failure_mode": failure_mode, "category": category},
                    )
                    soma.plasticity.graph.propagate_tension()
                graph_touched = True

            if graph_touched:
                soma.plasticity.save()

            # Persist updated critic observation stats atomically alongside plasticity.
            soma.critic.save(soma.world_model_dir)

            plasticity_now = _plasticity_telemetry(soma)
            critic_now = _critic_telemetry(soma)
            delta = {
                "observations_added": int(critic_now["observations"]) - before_obs,
                "lessons_added": int(plasticity_now["lesson_count"]) - before_lessons,
                "replay_added": int(plasticity_now["replay_count"]) - before_replay,
                "critic": critic_now,
                "plasticity": plasticity_now,
                "relational_graph": _relational_graph_telemetry(soma),
                "curiosity_priorities": _curiosity_telemetry(soma),
            }

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "verdict_id": verdict_id,
                "turn_id": turn_id,
                "passed": passed,
                "delta": delta,
            },
        )


def make_living_server(
    bundle: Soma | Bundle | str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8088,
    generate_fn: GenerateFn | None = None,
    api_token: str | None = None,
) -> SomaLivingServer:
    """Create a configured :class:`SomaLivingServer` bound to ``(host, port)``."""
    soma = bundle if isinstance(bundle, Soma) else Soma(bundle)
    return SomaLivingServer((host, int(port)), soma, generate_fn=generate_fn, api_token=api_token)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Soma Unified Living Server.")
    parser.add_argument("bundle", help="Path to the .soma bundle directory")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8088, help="Bind port (default: 8088)")
    parser.add_argument("--token", default=None, help="optional Bearer API token (default: $SOMA_SERVER_TOKEN)")
    args = parser.parse_args(argv)

    srv = make_living_server(args.bundle, host=args.host, port=args.port, api_token=args.token)
    print(f"Soma Living Server listening on {srv.base_url} (bundle={args.bundle})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
import inspect
import json
import logging
import math
import threading
import time
import urllib.parse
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


def _extract_prompt_and_history(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, str]], list[str]]:
    """Split OpenAI ``messages`` into ``(prompt, history, caller_system_parts)``."""
    caller_system: list[str] = []
    non_system: list[dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, list):
            # Support multimodal-style content arrays by extracting text parts.
            content = "\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        text = "" if content is None else str(content)
        if role == "system":
            if text.strip():
                caller_system.append(text.strip())
        else:
            non_system.append({"role": role, "content": text})

    if not non_system:
        return "", [], caller_system

    last_user_idx = -1
    for i in range(len(non_system) - 1, -1, -1):
        if non_system[i]["role"] == "user":
            last_user_idx = i
            break

    if last_user_idx >= 0:
        prompt = non_system[last_user_idx]["content"]
        history = non_system[:last_user_idx]
    else:
        prompt = non_system[-1]["content"]
        history = non_system[:-1]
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


def _plasticity_telemetry(soma: Soma) -> dict[str, Any]:
    p = soma.plasticity
    pad = p.scratchpad
    replay = p.read_surprise_replay()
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
        "replay_count": len(replay),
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
    ranked = soma.plasticity.curiosity_priorities(agg="sum")
    return [{"category": cat, "surprise_mass": float(score)} for cat, score in ranked]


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
            "name": str(manifest.get("name") or soma.bundle.root.name),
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
    const r = await fetch("/v1/soma/state");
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
    headers: {"Content-Type": "application/json"},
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
    headers: {"Content-Type": "application/json"},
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

    def __init__(
        self,
        server_address: tuple[str, int],
        soma: Soma,
        *,
        generate_fn: GenerateFn | None = None,
    ) -> None:
        self.soma = soma
        self.generate_fn = generate_fn
        self.lock = threading.RLock()
        self.started_at = int(time.time())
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
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, raw, "application/json; charset=utf-8")

    def _send_error_json(self, status: int, message: str, *, err_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": err_type}})

    def _read_json_body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("invalid Content-Length header") from exc
        if length < 0 or length > 16 * 1024 * 1024:
            raise ValueError("request body size out of range")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    # ------------------------------------------------------------ routing

    def do_OPTIONS(self) -> None:
        self._send_bytes(HTTPStatus.NO_CONTENT, b"", "text/plain; charset=utf-8")

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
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
        try:
            body = self._read_json_body()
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
            model_id = str(spine.get("model_id") or manifest.get("name") or "soma")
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
                        "bundle": str(manifest.get("name") or soma.bundle.root.name),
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
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("`messages` must be a non-empty list of message objects")

        prompt, history, caller_system = _extract_prompt_and_history(messages)
        if not prompt.strip() and not history:
            raise ValueError("`messages` must contain at least one non-empty user message")

        raw_best_of = body.get("best_of", 1)
        try:
            best_of = max(1, int(raw_best_of))
        except (TypeError, ValueError) as exc:
            raise ValueError("`best_of` must be a positive integer") from exc

        raw_domains = body.get("domains") or []
        if not isinstance(raw_domains, list):
            raise ValueError("`domains` must be a list of strings")
        domains = [str(d) for d in raw_domains]
        role = str(body.get("role") or "chat")
        session = str(body.get("session") or "")
        gen_params = {k: body[k] for k in _GEN_PARAM_KEYS if k in body}

        with self.server.lock:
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
            raise ValueError("`passed` (bool) is required")
        turn_id = str(body.get("turn_id") or "")
        passed = bool(body["passed"])
        verifier = str(body.get("verifier") or "")
        detail = str(body.get("detail") or "")
        failure_mode = str(body.get("failure_mode") or "")
        category = str(body.get("category") or "")
        session = str(body.get("session") or "")
        prompt = str(body.get("prompt") or "")
        response = str(body.get("response") or "")

        with self.server.lock:
            soma = self.server.soma
            soma.reload()

            before_lessons = len(soma.plasticity.scratchpad.notes)
            before_replay = len(soma.plasticity.read_surprise_replay())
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
            node_id = str(body.get("node_id") or "").strip()
            if node_id:
                node_kind = str(body.get("node_kind") or "entity")
                if node_kind not in NODE_KINDS:
                    node_kind = "entity"
                node_label = str(body.get("node_label") or node_id)
                if passed:
                    soma.plasticity.graph.resolve_node(node_id)
                else:
                    energy = float(body.get("node_energy", 0.9))
                    if math.isnan(energy) or energy <= 0.0:
                        energy = 0.9
                    soma.plasticity.graph.upsert_node(
                        node_id,
                        node_kind,
                        label=node_label,
                        energy=energy,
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
) -> SomaLivingServer:
    """Create a configured :class:`SomaLivingServer` bound to ``(host, port)``."""
    soma = bundle if isinstance(bundle, Soma) else Soma(bundle)
    return SomaLivingServer((host, int(port)), soma, generate_fn=generate_fn)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Soma Unified Living Server.")
    parser.add_argument("bundle", help="Path to the .soma bundle directory")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8088, help="Bind port (default: 8088)")
    args = parser.parse_args(argv)

    srv = make_living_server(args.bundle, host=args.host, port=args.port)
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

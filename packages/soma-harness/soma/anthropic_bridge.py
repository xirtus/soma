# SPDX-License-Identifier: GPL-3.0-or-later
"""Anthropic $200/mo Cloud Escalation & 50%-Off Batch API Toolkit.

Provides:
- :class:`MonthlyBudgetGuard`: Atomic per-month (``YYYY-MM``) USD spend
  ledger with hard cap enforcement and 50% Batch API discount accounting.
- :class:`AnthropicCloudClient`: Zero-dependency stdlib ``urllib.request``
  client for ``/v1/messages``, ``/v1/messages/batches``, batch polling, and
  Tier-1 JEPA confidence/surprise escalation gating from local Zebra/MLX.
- Batch JSONL payload builders for Bobbin shader lowering, Kaleidoscope web
  compatibility, Self-Hosting build triage, and Synctank/Metaspace/3JSE
  content pipelines.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .util import append_jsonl, atomic_write, file_lock, now

BUDGET_LEDGER_SCHEMA = "soma.anthropic_budget/0.1"
TRACE_RECORD_SCHEMA = "soma.mmsp_trace/0.1"
DEFAULT_MONTHLY_CAP_USD = 200.0
DEFAULT_MODEL = "claude-sonnet-4-5"
DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"

# Standard Anthropic API rates in USD per 1,000,000 tokens: (input, output).
# Batch API jobs receive a 50% discount on both input and output token rates.
MODEL_PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-3-7-sonnet-20250219": (3.00, 15.00),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-opus-4-5": (5.00, 25.00),
    "claude-opus-4-5-20251101": (5.00, 25.00),
    "claude-opus-4-1": (15.00, 75.00),
    "claude-opus-4-20250514": (15.00, 75.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
}

_MONTH_KEY_RE = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])$")
_CUSTOM_ID_SAFE_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_THINK_TAG_RE = re.compile(
    r"<\|think\|>(.*?)</\|think\|>|<think>(.*?)</think>",
    re.DOTALL,
)


def parse_interleaved_think_blocks(text: str) -> list[dict[str, Any]]:
    """Parse ``<|think|>...</|think|>`` and ``<think>...</think>`` tags into canonical blocks.

    Returns an ordered list of ``{"type": "thinking", "thinking": ...}`` and
    ``{"type": "text", "text": ...}`` dicts preserving interleaved structure.
    """
    if not text:
        return []
    blocks: list[dict[str, Any]] = []
    pos = 0
    for match in _THINK_TAG_RE.finditer(text):
        pre = text[pos : match.start()].strip()
        if pre:
            blocks.append({"type": "text", "text": pre})
        thought_raw = match.group(1) if match.group(1) is not None else (match.group(2) or "")
        thought = thought_raw.strip()
        if thought:
            blocks.append({"type": "thinking", "thinking": thought})
        pos = match.end()
    tail = text[pos:].strip()
    if tail:
        blocks.append({"type": "text", "text": tail})
    return blocks


def canonical_blocks_to_anthropic(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert canonical MMSP blocks into Anthropic Messages API content blocks.

    Preserves ``thinking`` blocks and their ``signature`` fields as well as
    ``text``, ``tool_call`` (mapped to ``tool_use``), and ``tool_result`` blocks
    across multi-step tool handoffs.
    """
    converted: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("each canonical block must be a dict")
        btype = block.get("type")
        if btype == "thinking":
            out_block: dict[str, Any] = {
                "type": "thinking",
                "thinking": str(block.get("thinking", block.get("text", ""))),
            }
            if "signature" in block and block["signature"] is not None:
                out_block["signature"] = str(block["signature"])
            converted.append(out_block)
        elif btype == "redacted_thinking":
            converted.append(
                {
                    "type": "redacted_thinking",
                    "data": str(block.get("data", "")),
                }
            )
        elif btype == "text":
            converted.append(
                {
                    "type": "text",
                    "text": str(block.get("text", "")),
                }
            )
        elif btype in ("tool_call", "tool_use"):
            raw_input = block.get("input")
            if raw_input is None and "arguments" in block:
                raw_input = block["arguments"]
            if isinstance(raw_input, str):
                try:
                    parsed_input: Any = json.loads(raw_input) if raw_input.strip() else {}
                except json.JSONDecodeError:
                    parsed_input = {"raw": raw_input}
            elif isinstance(raw_input, dict):
                parsed_input = dict(raw_input)
            elif raw_input is None:
                parsed_input = {}
            else:
                parsed_input = raw_input
            converted.append(
                {
                    "type": "tool_use",
                    "id": str(block.get("id", "")),
                    "name": str(block.get("name", "")),
                    "input": parsed_input,
                }
            )
        elif btype == "tool_result":
            raw_content = block.get("content", "")
            if isinstance(raw_content, list):
                converted_content: Any = [
                    canonical_blocks_to_anthropic([item])[0]
                    if isinstance(item, dict) and "type" in item
                    else item
                    for item in raw_content
                ]
            else:
                converted_content = raw_content
            out_result: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": str(block.get("tool_use_id", block.get("tool_call_id", ""))),
                "content": converted_content,
            }
            if "is_error" in block:
                out_result["is_error"] = bool(block["is_error"])
            converted.append(out_result)
        else:
            converted.append(dict(block))
    return converted


def anthropic_response_to_canonical(resp: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical MMSP ``content_blocks``, ``visible_text``, and ``thinking_text``
    from an Anthropic Messages API response.
    """
    raw_content = resp.get("content", [])
    content_blocks: list[dict[str, Any]] = []
    visible_parts: list[str] = []
    thinking_parts: list[str] = []

    if isinstance(raw_content, str):
        for sub in parse_interleaved_think_blocks(raw_content):
            content_blocks.append(sub)
            if sub["type"] == "thinking":
                thinking_parts.append(sub["thinking"])
            elif sub["type"] == "text":
                visible_parts.append(sub["text"])
    elif isinstance(raw_content, list):
        for block in raw_content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "thinking":
                thinking_val = str(block.get("thinking", ""))
                canon_thinking: dict[str, Any] = {
                    "type": "thinking",
                    "thinking": thinking_val,
                }
                if "signature" in block and block["signature"] is not None:
                    canon_thinking["signature"] = str(block["signature"])
                content_blocks.append(canon_thinking)
                if thinking_val:
                    thinking_parts.append(thinking_val)
            elif btype == "text":
                raw_text = str(block.get("text", ""))
                if "<|think|>" in raw_text or "<think>" in raw_text:
                    for sub in parse_interleaved_think_blocks(raw_text):
                        content_blocks.append(sub)
                        if sub["type"] == "thinking":
                            thinking_parts.append(sub["thinking"])
                        elif sub["type"] == "text":
                            visible_parts.append(sub["text"])
                else:
                    content_blocks.append({"type": "text", "text": raw_text})
                    visible_parts.append(raw_text)
            elif btype in ("tool_use", "tool_call"):
                raw_input = block.get("input")
                tool_input = (
                    dict(raw_input)
                    if isinstance(raw_input, dict)
                    else (raw_input if raw_input is not None else {})
                )
                content_blocks.append(
                    {
                        "type": "tool_call",
                        "id": str(block.get("id", "")),
                        "name": str(block.get("name", "")),
                        "input": tool_input,
                    }
                )
            elif btype == "tool_result":
                canon_res: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": str(block.get("tool_use_id", block.get("tool_call_id", ""))),
                    "content": block.get("content", ""),
                }
                if "is_error" in block:
                    canon_res["is_error"] = bool(block["is_error"])
                content_blocks.append(canon_res)
            else:
                content_blocks.append(dict(block))

    usage = dict(resp["usage"]) if isinstance(resp.get("usage"), dict) else {}
    return {
        "id": resp.get("id"),
        "model": resp.get("model"),
        "role": resp.get("role", "assistant"),
        "stop_reason": resp.get("stop_reason"),
        "content_blocks": content_blocks,
        "visible_text": "".join(visible_parts),
        "thinking_text": "\n".join(p for p in thinking_parts if p),
        "usage": usage,
    }


class AnthropicBridgeError(RuntimeError):
    """Base error for Anthropic cloud bridge failures."""


class BudgetExceededError(AnthropicBridgeError):
    """Raised when a cloud or batch request would exceed the monthly USD cap."""


class AnthropicAPIError(AnthropicBridgeError):
    """Raised when the Anthropic HTTP API returns an error status."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str = "",
        body: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.body = body


def resolve_model_pricing(model: str) -> tuple[float, float]:
    """Return ``(input_usd_per_mtok, output_usd_per_mtok)`` for ``model``."""
    m = model.strip().lower()
    if m in MODEL_PRICING_PER_MTOK:
        return MODEL_PRICING_PER_MTOK[m]
    for prefix, rates in MODEL_PRICING_PER_MTOK.items():
        if m.startswith(prefix):
            return rates
    if "opus-4-5" in m:
        return (5.00, 25.00)
    if "opus" in m:
        return (15.00, 75.00)
    if "haiku-4-5" in m:
        return (1.00, 5.00)
    if "haiku" in m:
        return (0.80, 4.00)
    return (3.00, 15.00)


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    is_batch: bool = False,
) -> float:
    """Estimate USD cost for a request, applying 50% off when ``is_batch=True``."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("token counts must be non-negative")
    in_rate, out_rate = resolve_model_pricing(model)
    full_cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    if is_batch:
        full_cost *= 0.5
    return round(full_cost, 8)


def _blank_month_entry(cap_usd: float) -> dict[str, Any]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "batch_discount_applied": False,
        "batch_discount_usd": 0.0,
        "spent_usd": 0.0,
        "remaining_usd": round(float(cap_usd), 8),
        "requests": 0,
        "batch_requests": 0,
        "by_model": {},
        "updated_at": now(),
    }


class MonthlyBudgetGuard:
    """Atomic per-month (``YYYY-MM``) USD budget ledger for Anthropic API calls.

    Tracks cumulative ``input_tokens``, ``output_tokens``, ``spent_usd``,
    ``remaining_usd``, and ``batch_discount_applied`` in a JSON file protected
    by an advisory lock and ``atomic_write``.
    """

    def __init__(
        self,
        ledger_path: Path | str,
        *,
        monthly_cap_usd: float = DEFAULT_MONTHLY_CAP_USD,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if monthly_cap_usd < 0:
            raise ValueError("monthly_cap_usd must be non-negative")
        self.ledger_path = Path(ledger_path)
        self.monthly_cap_usd = float(monthly_cap_usd)
        self._clock = clock
        self._lock_path = self.ledger_path.parent / f".{self.ledger_path.name}.lock"

    def current_month(self, month: str | None = None) -> str:
        """Return validated ``YYYY-MM`` month key."""
        if month is not None:
            if not _MONTH_KEY_RE.match(month):
                raise ValueError(f"invalid YYYY-MM month key: {month!r}")
            return month
        dt = self._clock() if self._clock is not None else datetime.now(timezone.utc)
        return dt.strftime("%Y-%m")

    def _load_ledger(self) -> dict[str, Any]:
        if not self.ledger_path.exists():
            return {
                "schema": BUDGET_LEDGER_SCHEMA,
                "monthly_cap_usd": self.monthly_cap_usd,
                "months": {},
            }
        raw = self.ledger_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise AnthropicBridgeError(f"corrupt budget ledger: {self.ledger_path}")
        data.setdefault("schema", BUDGET_LEDGER_SCHEMA)
        data["monthly_cap_usd"] = self.monthly_cap_usd
        months = data.setdefault("months", {})
        if not isinstance(months, dict):
            raise AnthropicBridgeError(f"corrupt budget ledger months: {self.ledger_path}")
        return data

    def _save_ledger(self, data: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
        atomic_write(self.ledger_path, payload)

    def get_month_summary(self, month: str | None = None) -> dict[str, Any]:
        """Return a copy of the ledger summary for ``month`` (default: current UTC month)."""
        month_key = self.current_month(month)
        data = self._load_ledger()
        entry = data["months"].get(month_key)
        if entry is None:
            entry = _blank_month_entry(self.monthly_cap_usd)
        out = dict(entry)
        out["month"] = month_key
        out["monthly_cap_usd"] = self.monthly_cap_usd
        out["remaining_usd"] = max(
            0.0, round(self.monthly_cap_usd - float(out.get("spent_usd", 0.0)), 8)
        )
        return out

    def check_can_spend(self, estimated_usd: float, *, month: str | None = None) -> None:
        """Raise :class:`BudgetExceededError` if ``spent + estimated > monthly_cap_usd``."""
        if estimated_usd < 0:
            raise ValueError("estimated_usd must be non-negative")
        summary = self.get_month_summary(month)
        spent = float(summary["spent_usd"])
        if spent + float(estimated_usd) > self.monthly_cap_usd:
            raise BudgetExceededError(
                f"Monthly Anthropic budget exceeded for {summary['month']}: "
                f"spent=${spent:.4f} + est=${estimated_usd:.4f} > cap=${self.monthly_cap_usd:.2f}"
            )

    def record_usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        *,
        is_batch: bool = False,
        month: str | None = None,
    ) -> dict[str, Any]:
        """Record token usage for ``model``, applying 50% off when ``is_batch=True``."""
        month_key = self.current_month(month)
        full_cost = estimate_cost_usd(model, input_tokens, output_tokens, is_batch=False)
        cost_usd = estimate_cost_usd(model, input_tokens, output_tokens, is_batch=is_batch)
        discount_usd = round(full_cost - cost_usd, 8) if is_batch else 0.0

        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self._lock_path):
            data = self._load_ledger()
            months = data["months"]
            entry = months.get(month_key)
            if entry is None:
                entry = _blank_month_entry(self.monthly_cap_usd)
                months[month_key] = entry

            entry["input_tokens"] = int(entry.get("input_tokens", 0)) + int(input_tokens)
            entry["output_tokens"] = int(entry.get("output_tokens", 0)) + int(output_tokens)
            entry["spent_usd"] = round(float(entry.get("spent_usd", 0.0)) + cost_usd, 8)
            entry["remaining_usd"] = max(
                0.0, round(self.monthly_cap_usd - entry["spent_usd"], 8)
            )
            entry["batch_discount_applied"] = bool(
                entry.get("batch_discount_applied", False) or is_batch
            )
            entry["batch_discount_usd"] = round(
                float(entry.get("batch_discount_usd", 0.0)) + discount_usd, 8
            )
            entry["requests"] = int(entry.get("requests", 0)) + 1
            if is_batch:
                entry["batch_requests"] = int(entry.get("batch_requests", 0)) + 1

            by_model = entry.setdefault("by_model", {})
            model_bucket = by_model.setdefault(
                model,
                {"input_tokens": 0, "output_tokens": 0, "spent_usd": 0.0, "requests": 0},
            )
            model_bucket["input_tokens"] += int(input_tokens)
            model_bucket["output_tokens"] += int(output_tokens)
            model_bucket["spent_usd"] = round(model_bucket["spent_usd"] + cost_usd, 8)
            model_bucket["requests"] += 1
            entry["updated_at"] = now()

            self._save_ledger(data)

        return {
            "month": month_key,
            "model": model,
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "is_batch": bool(is_batch),
            "batch_discount_applied": bool(is_batch),
            "cost_usd": cost_usd,
            "discount_usd": discount_usd,
            "spent_usd": entry["spent_usd"],
            "remaining_usd": entry["remaining_usd"],
            "monthly_cap_usd": self.monthly_cap_usd,
        }


def _estimate_message_tokens(prompt: str, system: str = "") -> int:
    return max(1, (len(system) + len(prompt)) // 4)


def _estimate_batch_cost_usd(requests: list[dict[str, Any]]) -> float:
    total = 0.0
    for item in requests:
        params = item.get("params", {})
        model = str(params.get("model") or DEFAULT_MODEL)
        max_tokens = int(params.get("max_tokens") or 2048)
        system = str(params.get("system") or "")
        msgs = params.get("messages") or []
        content_len = sum(len(str(m.get("content", ""))) for m in msgs if isinstance(m, dict))
        est_in = max(1, (len(system) + content_len) // 4)
        total += estimate_cost_usd(model, est_in, max_tokens, is_batch=True)
    return round(total, 8)


class AnthropicCloudClient:
    """Stdlib ``urllib.request`` client for Anthropic Messages & Batch APIs."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        budget_guard: MonthlyBudgetGuard | None = None,
        ledger_path: Path | str | None = None,
        monthly_cap_usd: float = DEFAULT_MONTHLY_CAP_USD,
        anthropic_version: str = DEFAULT_ANTHROPIC_VERSION,
        timeout_s: float = 60.0,
    ) -> None:
        self._explicit_api_key = api_key
        self.base_url = base_url.rstrip("/")
        if budget_guard is not None:
            self.budget_guard: MonthlyBudgetGuard | None = budget_guard
        elif ledger_path is not None:
            self.budget_guard = MonthlyBudgetGuard(
                Path(ledger_path), monthly_cap_usd=monthly_cap_usd
            )
        else:
            self.budget_guard = None
        self.anthropic_version = anthropic_version
        self.timeout_s = float(timeout_s)

    def _resolve_api_key(self) -> str:
        key = self._explicit_api_key if self._explicit_api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        key = key.strip()
        if not key:
            raise AnthropicBridgeError(
                "ANTHROPIC_API_KEY is not set; export ANTHROPIC_API_KEY before calling Anthropic APIs."
            )
        return key

    def _headers(self, *, content_type: str | None = "application/json") -> dict[str, str]:
        headers = {
            "x-api-key": self._resolve_api_key(),
            "anthropic-version": self.anthropic_version,
            "accept": "application/json",
        }
        if content_type:
            headers["content-type"] = content_type
        return headers

    def _request_raw(
        self,
        method: str,
        url_or_path: str,
        payload: dict[str, Any] | None = None,
    ) -> bytes:
        url = (
            url_or_path
            if url_or_path.startswith(("http://", "https://"))
            else f"{self.base_url}{url_or_path}"
        )
        data = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None
            else None
        )
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(content_type="application/json" if data is not None else None),
            method=method.upper(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            raw_body = exc.read().decode("utf-8", errors="replace")
            err_type = ""
            err_msg = raw_body or str(exc)
            try:
                parsed = json.loads(raw_body)
                if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                    err_type = str(parsed["error"].get("type", ""))
                    err_msg = str(parsed["error"].get("message", err_msg))
            except json.JSONDecodeError:
                pass
            raise AnthropicAPIError(
                f"Anthropic HTTP {exc.code}: {err_msg}",
                status_code=exc.code,
                error_type=err_type,
                body=raw_body,
            ) from exc
        except urllib.error.URLError as exc:
            raise AnthropicAPIError(f"Anthropic network error: {exc.reason}") from exc

    def _request_json(
        self,
        method: str,
        url_or_path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw = self._request_raw(method, url_or_path, payload=payload)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise AnthropicAPIError("Anthropic response was not a JSON object")
        return parsed

    @staticmethod
    def should_escalate_from_local(
        local_pass_prob: float,
        epistemic_surprise: float,
        *,
        prob_floor: float = 0.55,
        surprise_ceil: float = 0.45,
    ) -> bool:
        """Route easy tasks to fast local Zebra/MLX and escalate uncertain ones to Claude.

        Returns ``True`` when Tier-1 JEPA confidence drops below ``prob_floor`` or
        epistemic surprise exceeds ``surprise_ceil``.
        """
        return bool(local_pass_prob < prob_floor or epistemic_surprise > surprise_ceil)

    @staticmethod
    def extract_text(response: dict[str, Any]) -> str:
        """Extract concatenated text blocks from an Anthropic Messages response."""
        parts: list[str] = []
        for block in response.get("content", []):
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)

    def messages(
        self,
        prompt: str,
        *,
        system: str = "",
        model: str = DEFAULT_MODEL,
        max_tokens: int = 2048,
        temperature: float | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /v1/messages`` while enforcing :class:`MonthlyBudgetGuard`."""
        if self.budget_guard is not None:
            est_in = _estimate_message_tokens(prompt, system)
            est_usd = estimate_cost_usd(model, est_in, max_tokens, is_batch=False)
            self.budget_guard.check_can_spend(est_usd)

        body: dict[str, Any] = {
            "model": model,
            "max_tokens": int(max_tokens),
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            body["system"] = system
        if temperature is not None:
            body["temperature"] = float(temperature)
        if extra_params:
            body.update(extra_params)

        resp = self._request_json("POST", "/v1/messages", payload=body)
        if self.budget_guard is not None:
            usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
            in_tok = int(usage.get("input_tokens", 0) or 0)
            out_tok = int(usage.get("output_tokens", 0) or 0)
            used_model = str(resp.get("model") or model)
            self.budget_guard.record_usage(used_model, in_tok, out_tok, is_batch=False)
        return resp

    def messages_create(
        self,
        prompt: str | None = None,
        *,
        messages: list[dict[str, Any]] | None = None,
        system: str = "",
        model: str = DEFAULT_MODEL,
        max_tokens: int = 2048,
        temperature: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        thinking: dict[str, Any] | None = None,
        extra_params: dict[str, Any] | None = None,
        trace_id: str | None = None,
        trace_log_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /v1/messages`` with MMSP canonical block support and JSONL tracing.

        Supports either a single ``prompt`` string or multi-turn ``messages`` containing
        ``content`` or canonical ``content_blocks`` (preserving ``thinking`` + ``signature``,
        ``text``, ``tool_call``, and ``tool_result`` blocks). Appends a zero-DB JSONL trace
        record to ``trace_log_path`` when provided without logging API keys or headers.
        """
        if prompt is not None and messages is not None:
            raise ValueError("pass either 'prompt' or 'messages', not both")
        if prompt is None and not messages:
            raise ValueError("either 'prompt' or 'messages' must be provided")

        if prompt is not None:
            api_messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        else:
            api_messages = []
            for msg in messages or []:
                if not isinstance(msg, dict):
                    raise ValueError("each message must be a dict")
                role = str(msg.get("role", "user"))
                if msg.get("content_blocks") is not None:
                    content: Any = canonical_blocks_to_anthropic(msg["content_blocks"])
                elif isinstance(msg.get("content"), list):
                    content = canonical_blocks_to_anthropic(msg["content"])
                else:
                    content = msg.get("content", "")
                api_messages.append({"role": role, "content": content})

        if self.budget_guard is not None:
            content_chars = sum(
                len(m["content"])
                if isinstance(m["content"], str)
                else len(json.dumps(m["content"], ensure_ascii=False))
                for m in api_messages
            )
            est_in = max(1, (len(system) + content_chars) // 4)
            est_usd = estimate_cost_usd(model, est_in, max_tokens, is_batch=False)
            self.budget_guard.check_can_spend(est_usd)

        body: dict[str, Any] = {
            "model": model,
            "max_tokens": int(max_tokens),
            "messages": api_messages,
        }
        if system:
            body["system"] = system
        if temperature is not None:
            body["temperature"] = float(temperature)
        if tools is not None:
            body["tools"] = tools
        if thinking is not None:
            body["thinking"] = thinking
        if extra_params:
            body.update(extra_params)

        resp = self._request_json("POST", "/v1/messages", payload=body)
        usage = dict(resp["usage"]) if isinstance(resp.get("usage"), dict) else {}
        in_tok = int(usage.get("input_tokens", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
        used_model = str(resp.get("model") or model)
        cost_usd = estimate_cost_usd(used_model, in_tok, out_tok, is_batch=False)

        if self.budget_guard is not None:
            self.budget_guard.record_usage(used_model, in_tok, out_tok, is_batch=False)

        resolved_trace_id = (
            trace_id.strip()
            if isinstance(trace_id, str) and trace_id.strip()
            else f"trace_{uuid.uuid4().hex[:12]}"
        )
        canonical = anthropic_response_to_canonical(resp)
        canonical_blocks = canonical["content_blocks"]

        if trace_log_path is not None:
            trace_dest = Path(trace_log_path)
            trace_dest.parent.mkdir(parents=True, exist_ok=True)
            trace_record = {
                "schema": TRACE_RECORD_SCHEMA,
                "ts": now(),
                "trace_id": resolved_trace_id,
                "model": used_model,
                "provider": "anthropic",
                "blocks": canonical_blocks,
                "usage": {
                    **usage,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                },
                "cost_usd": cost_usd,
            }
            append_jsonl(trace_dest, trace_record)

        result = dict(resp)
        result["trace_id"] = resolved_trace_id
        result["canonical_blocks"] = canonical_blocks
        result["visible_text"] = canonical["visible_text"]
        result["thinking_text"] = canonical["thinking_text"]
        result["cost_usd"] = cost_usd
        return result

    def submit_batch(self, requests: list[dict[str, Any]]) -> dict[str, Any]:
        """Submit a 50%-off batch job to ``POST /v1/messages/batches``."""
        if not requests:
            raise ValueError("requests must be non-empty")
        for idx, item in enumerate(requests):
            if not isinstance(item, dict) or "custom_id" not in item or "params" not in item:
                raise ValueError(f"batch item {idx} must contain 'custom_id' and 'params'")
        if self.budget_guard is not None:
            est_usd = _estimate_batch_cost_usd(requests)
            self.budget_guard.check_can_spend(est_usd)
        return self._request_json("POST", "/v1/messages/batches", payload={"requests": requests})

    def poll_batch(self, batch_id: str) -> dict[str, Any]:
        """Poll batch status via ``GET /v1/messages/batches/{batch_id}``."""
        bid = batch_id.strip()
        if not bid:
            raise ValueError("batch_id must be non-empty")
        quoted = urllib.parse.quote(bid, safe="")
        return self._request_json("GET", f"/v1/messages/batches/{quoted}")

    def fetch_batch_results(
        self,
        batch_id_or_url: str,
        *,
        record_budget: bool = True,
    ) -> list[dict[str, Any]]:
        """Download batch JSONL results and optionally record 50%-off token usage."""
        target = batch_id_or_url.strip()
        if not target:
            raise ValueError("batch_id_or_url must be non-empty")
        if target.startswith(("http://", "https://")):
            results_url = target
        else:
            quoted = urllib.parse.quote(target, safe="")
            results_url = f"/v1/messages/batches/{quoted}/results"
        raw = self._request_raw("GET", results_url)
        rows: list[dict[str, Any]] = []
        for line in raw.decode("utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows.append(item)
            if record_budget and self.budget_guard is not None:
                res = item.get("result") if isinstance(item, dict) else None
                if isinstance(res, dict) and res.get("type") == "succeeded":
                    msg = res.get("message") or {}
                    usage = msg.get("usage") or {}
                    in_tok = int(usage.get("input_tokens", 0) or 0)
                    out_tok = int(usage.get("output_tokens", 0) or 0)
                    used_model = str(msg.get("model") or DEFAULT_MODEL)
                    self.budget_guard.record_usage(used_model, in_tok, out_tok, is_batch=True)
        return rows


# ---------------------------------------------------------------------------
# Ready-to-Run Batch API Job Builders (50%-off JSONL payloads)
# ---------------------------------------------------------------------------


def _sanitize_custom_id(raw_id: Any, prefix: str, idx: int) -> str:
    candidate = str(raw_id or f"{prefix}-{idx:04d}").strip()
    cleaned = _CUSTOM_ID_SAFE_RE.sub("-", candidate).strip("-")
    if not cleaned:
        cleaned = f"{prefix}-{idx:04d}"
    return cleaned[:64]


def _make_batch_request(
    *,
    custom_id: str,
    system: str,
    user_prompt: str,
    model: str,
    max_tokens: int,
) -> dict[str, Any]:
    return {
        "custom_id": custom_id,
        "params": {
            "model": model,
            "max_tokens": int(max_tokens),
            "system": system,
            "messages": [{"role": "user", "content": user_prompt}],
        },
    }


def _format_fields(item: dict[str, Any], header: str, keys: tuple[str, ...]) -> str:
    lines = [header]
    for key in keys:
        val = item.get(key)
        if val not in (None, "", [], {}):
            lines.append(f"## {key}\n{val}")
    extra = {k: v for k, v in item.items() if k not in set(keys) | {"id", "custom_id"}}
    if extra:
        lines.append(f"## metadata\n{json.dumps(extra, ensure_ascii=False, indent=2)}")
    return "\n\n".join(lines)


def _build_batch(
    items: list[dict[str, Any]],
    *,
    prefix: str,
    system: str,
    fields: tuple[str, ...],
    id_keys: tuple[str, ...],
    title_keys: tuple[str, ...],
    header_label: str,
    model: str,
    max_tokens: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, item in enumerate(items):
        raw_id = next((item.get(k) for k in id_keys if item.get(k)), None)
        cid = _sanitize_custom_id(raw_id, prefix, idx)
        if cid in seen:
            suffix = f"-{idx}"
            cid = f"{cid[: 64 - len(suffix)]}{suffix}"
        seen.add(cid)
        label = next((item.get(k) for k in title_keys if item.get(k)), cid)
        prompt = _format_fields(item, f"{header_label} ({label}):", fields)
        out.append(
            _make_batch_request(
                custom_id=cid,
                system=system,
                user_prompt=prompt,
                model=model,
                max_tokens=max_tokens,
            )
        )
    return out


def build_bobbin_shader_batch(
    kernels: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 4096,
) -> list[dict[str, Any]]:
    """Build Anthropic Batch API payloads for Bobbin SPIR-V -> sm_86 shader lowering."""
    return _build_batch(
        kernels,
        prefix="bobbin",
        system=(
            "You are a GPU compiler engineer working on Bobbin (SPIR-V compute to NVIDIA "
            "Ampere sm_86 SASS for SexOS Satin). Analyze the kernel IR/lowering failure, "
            "compare against nvdisasm encoding constraints, and return a concise root-cause "
            "diagnosis plus a minimal Rust patch."
        ),
        fields=("name", "arch", "spirv", "ir", "sass", "nvdisasm_expected", "issue", "notes"),
        id_keys=("custom_id", "id", "name"),
        title_keys=("name",),
        header_label="Bobbin shader kernel review",
        model=model,
        max_tokens=max_tokens,
    )


def build_kaleidoscope_compat_batch(
    cases: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 4096,
) -> list[dict[str, Any]]:
    """Build Anthropic Batch API payloads for Kaleidoscope browser/web-compat cases."""
    return _build_batch(
        cases,
        prefix="kaleidoscope",
        system=(
            "You are a browser engine engineer working on Kaleidoscope (SexOS). "
            "Diagnose DOM/CSS/JS compatibility failures against web specifications, "
            "identify the missing or divergent behavior, and propose a minimal, testable fix."
        ),
        fields=("name", "url", "spec", "dom_api", "css_feature", "js_api", "expected", "actual", "error", "notes"),
        id_keys=("custom_id", "id", "name"),
        title_keys=("name", "url"),
        header_label="Kaleidoscope compatibility case",
        model=model,
        max_tokens=max_tokens,
    )


def build_build_triage_batch(
    logs: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 4096,
) -> list[dict[str, Any]]:
    """Build Anthropic Batch API payloads for self-hosting build & test failure triage."""
    return _build_batch(
        logs,
        prefix="triage",
        system=(
            "You are a systems build triage engineer for SexOS, Zebra, and Soma. "
            "Given compiler/linker/test stderr logs, classify the primary failure, pinpoint "
            "the exact file and symbol, and provide the smallest safe fix."
        ),
        fields=("crate", "target", "command", "exit_code", "stderr", "log", "output", "notes"),
        id_keys=("custom_id", "id", "crate", "target"),
        title_keys=("crate", "target"),
        header_label="Build failure triage",
        model=model,
        max_tokens=max_tokens,
    )


_CONTENT_PIPELINE_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "synctank": (
        "You are the Synctank content pipeline synthesizer. Transform raw technical notes, "
        "changelogs, or source artifacts into structured, accurate documentation and release "
        "summaries with zero fabricated metrics.",
        ("title", "topic", "source", "content", "audience", "format", "constraints"),
    ),
    "metaspace": (
        "You are the Metaspace knowledge-graph curation assistant. Extract canonical entities, "
        "claims, cross-links, and concise summaries in valid structured JSON/Markdown.",
        ("title", "namespace", "source", "content", "schema", "tags"),
    ),
    "3jse": (
        "You are the 3JSE interactive WebGL/Three.js scene & asset pipeline engineer. "
        "Produce deterministic scene specs, shader notes, or module refactors with clear "
        "performance budgets and verification checks.",
        ("title", "scene", "shader", "source", "content", "target_fps", "constraints"),
    ),
}


def build_content_pipeline_batch(
    items: list[dict[str, Any]],
    *,
    pipeline: str = "synctank",
    model: str = DEFAULT_MODEL,
    max_tokens: int = 4096,
) -> list[dict[str, Any]]:
    """Build Anthropic Batch API payloads for ``synctank``, ``metaspace``, or ``3jse``."""
    key = pipeline.strip().lower()
    if key not in _CONTENT_PIPELINE_SPECS:
        supported = ", ".join(sorted(_CONTENT_PIPELINE_SPECS))
        raise ValueError(f"unknown pipeline {pipeline!r}; expected one of: {supported}")
    system, fields = _CONTENT_PIPELINE_SPECS[key]
    return _build_batch(
        items,
        prefix=key,
        system=system,
        fields=fields,
        id_keys=("custom_id", "id", "title"),
        title_keys=("title",),
        header_label=f"Pipeline '{key}' item",
        model=model,
        max_tokens=max_tokens,
    )


def write_batch_jsonl(requests: list[dict[str, Any]], out_path: Path | str) -> Path:
    """Validate and atomically write Anthropic Batch API requests to ``out_path`` JSONL."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(requests):
        if not isinstance(item, dict):
            raise ValueError(f"request {idx} must be a dict")
        cid = item.get("custom_id")
        params = item.get("params")
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"request {idx} missing non-empty 'custom_id'")
        if cid in seen_ids:
            raise ValueError(f"duplicate custom_id {cid!r} in batch")
        seen_ids.add(cid)
        if not isinstance(params, dict):
            raise ValueError(f"request {idx} missing 'params' dict")
        for req_key in ("model", "max_tokens", "messages"):
            if req_key not in params:
                raise ValueError(f"request {idx} params missing {req_key!r}")
        lines.append(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
    payload = ("\n".join(lines) + "\n") if lines else ""
    atomic_write(dest, payload)
    return dest


__all__ = [
    "AnthropicAPIError",
    "AnthropicBridgeError",
    "AnthropicCloudClient",
    "BUDGET_LEDGER_SCHEMA",
    "BudgetExceededError",
    "DEFAULT_ANTHROPIC_VERSION",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DEFAULT_MONTHLY_CAP_USD",
    "MODEL_PRICING_PER_MTOK",
    "MonthlyBudgetGuard",
    "TRACE_RECORD_SCHEMA",
    "anthropic_response_to_canonical",
    "build_bobbin_shader_batch",
    "build_build_triage_batch",
    "build_content_pipeline_batch",
    "build_kaleidoscope_compat_batch",
    "canonical_blocks_to_anthropic",
    "estimate_cost_usd",
    "parse_interleaved_think_blocks",
    "resolve_model_pricing",
    "write_batch_jsonl",
]

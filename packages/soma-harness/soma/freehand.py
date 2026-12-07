# SPDX-License-Identifier: GPL-3.0-or-later
"""Soma Freehand Mode: minimalist single-tool bash harness with self-editable transcript."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .util import atomic_write

MIN_TIMEOUT_S = 1.0
MAX_TIMEOUT_S = 86400.0

FREEHAND_SYSTEM_PROMPT = """You are operating in a workspace directory with a single tool: `bash`.

Tool:
- `bash(command, timeout_s=30.0)`: Executes one bash command inside the workspace directory and returns `returncode`, `stdout`, `stderr`, `elapsed_s`, and `timed_out`. Any standard shell, compiler, Python, or git utilities installed on the host are available. You choose `timeout_s` per command between `1.0` and `86400.0` seconds to match instant checks or long-running builds, tests, and evaluations.

State and memory:
- `transcript.json` in the workspace root stores your conversation history as a JSON list of turn objects (`role`, `content`, and optional `meter`). Before appending any new turn, the harness reloads `transcript.json` from disk, so any edits, pruning, condensation, or deletions you apply to `transcript.json` via `bash` directly update your active context. Files created inside the workspace persist across turns.

Telemetry:
- Each turn carries a one-line Soma meter footer:
  `[soma] ctx=<used>k/<max>k | cache=<pct>% | t=<s>s | usd=$<cost> | jepa_p=<p> | surprise=<s> | tension=<t> | crafts=<names>`
  reporting context usage, prompt cache hit rate, command latency, estimated cost, JEPA predictive accuracy, surprise, epistemic tension, and mounted crafts.
"""

BASH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a single bash command inside the session workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run via bash -c."},
                "timeout_s": {
                    "type": "number",
                    "minimum": MIN_TIMEOUT_S,
                    "maximum": MAX_TIMEOUT_S,
                    "default": 30.0,
                    "description": "Command timeout in seconds (1.0 to 86400.0).",
                },
            },
            "required": ["command"],
        },
    },
}


class SomaMeter:
    """Formats the concise one-line per-turn epistemic and resource footer."""

    @staticmethod
    def format(
        *,
        ctx_k: float = 0.0,
        max_k: int | float = 64,
        cache_pct: float = 0.0,
        elapsed_s: float = 0.0,
        usd: float = 0.0,
        jepa_p: float = 0.0,
        surprise: float = 0.0,
        tension: float = 0.0,
        crafts: str | Sequence[str] = "none",
        ctx_tokens: int | None = None,
        max_context_tokens: int | None = None,
    ) -> str:
        """Render the single-line `[soma] ...` epistemic and resource telemetry footer."""
        if ctx_tokens is not None:
            ctx_k = ctx_tokens / 1000.0
        if max_context_tokens is not None:
            max_k = (
                max_context_tokens // 1000
                if max_context_tokens % 1000 == 0
                else round(max_context_tokens / 1000.0, 1)
            )

        if isinstance(crafts, str):
            crafts_str = crafts or "none"
        else:
            crafts_list = [str(c) for c in crafts if str(c)]
            crafts_str = ",".join(crafts_list) if crafts_list else "none"

        return (
            f"[soma] ctx={ctx_k:.1f}k/{max_k}k | cache={cache_pct:.0f}% | "
            f"t={elapsed_s:.1f}s | usd=${usd:.4f} | jepa_p={jepa_p:.2f} | "
            f"surprise={surprise:.2f} | tension={tension:.2f} | crafts={crafts_str}"
        )


def recommend_mode(model_params_b: float, *, recent_pass_rate: float = 0.0) -> str:
    """Graduated autonomy selector: guided for smaller struggling spines, freehand otherwise."""
    if model_params_b < 14.0 and recent_pass_rate < 0.7:
        return "guided"
    return "freehand"


class FreehandSession:
    """Minimalist bash-only session backed by a self-editable `<workdir>/transcript.json`."""

    recommend_mode = staticmethod(recommend_mode)

    def __init__(
        self,
        workdir: Path,
        *,
        mode: str = "freehand",
        max_context_tokens: int = 64000,
    ) -> None:
        if mode not in ("freehand", "guided"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'freehand' or 'guided'")
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.max_context_tokens = int(max_context_tokens)
        self.transcript_path = self.workdir / "transcript.json"
        if not self.transcript_path.exists():
            atomic_write(self.transcript_path, "[]\n")

    def load_transcript(self) -> list[dict[str, Any]]:
        """Read the current transcript directly from disk."""
        if not self.transcript_path.exists():
            return []
        raw = self.transcript_path.read_text("utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"{self.transcript_path} must contain a JSON list of turns")
        return data

    @property
    def transcript(self) -> list[dict[str, Any]]:
        """Live view of `transcript.json` on disk."""
        return self.load_transcript()

    def run_bash(self, command: str, *, timeout_s: float = 30.0) -> dict[str, Any]:
        """Execute a bash command in `workdir` with a clamped dynamic timeout."""
        effective_timeout = max(MIN_TIMEOUT_S, min(MAX_TIMEOUT_S, float(timeout_s)))
        t0 = time.monotonic()
        proc = subprocess.Popen(
            ["bash", "-c", command],
            cwd=self.workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=effective_timeout)
            elapsed_s = time.monotonic() - t0
            return {
                "returncode": proc.returncode,
                "stdout": stdout or "",
                "stderr": stderr or "",
                "elapsed_s": round(elapsed_s, 6),
                "timed_out": False,
            }
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
            elapsed_s = time.monotonic() - t0
            return {
                "returncode": -1,
                "stdout": stdout or "",
                "stderr": stderr or "",
                "elapsed_s": round(elapsed_s, 6),
                "timed_out": True,
            }

    def append_turn(
        self,
        role: str,
        content: str,
        *,
        meter_line: str = "",
    ) -> list[dict[str, Any]]:
        """Reload `transcript.json` from disk first, then append the new turn atomically."""
        turns = self.load_transcript()
        entry: dict[str, Any] = {"role": role, "content": content}
        if meter_line:
            entry["meter"] = meter_line
        turns.append(entry)
        atomic_write(
            self.transcript_path,
            json.dumps(turns, ensure_ascii=False, indent=2) + "\n",
        )
        return turns

    def estimate_context_tokens(self) -> int:
        """Rough character-based token estimate for the current on-disk transcript."""
        turns = self.load_transcript()
        return sum(len(json.dumps(turn, ensure_ascii=False)) for turn in turns) // 4

    def format_meter(
        self,
        *,
        ctx_tokens: int | None = None,
        cache_pct: float = 0.0,
        elapsed_s: float = 0.0,
        usd: float = 0.0,
        jepa_p: float = 0.0,
        surprise: float = 0.0,
        tension: float = 0.0,
        crafts: str | Sequence[str] = "none",
    ) -> str:
        """Format a SomaMeter footer using this session's on-disk context and budget."""
        used_tokens = self.estimate_context_tokens() if ctx_tokens is None else ctx_tokens
        return SomaMeter.format(
            ctx_tokens=used_tokens,
            max_context_tokens=self.max_context_tokens,
            cache_pct=cache_pct,
            elapsed_s=elapsed_s,
            usd=usd,
            jepa_p=jepa_p,
            surprise=surprise,
            tension=tension,
            crafts=crafts,
        )


__all__ = [
    "BASH_TOOL_SCHEMA",
    "FREEHAND_SYSTEM_PROMPT",
    "FreehandSession",
    "MAX_TIMEOUT_S",
    "MIN_TIMEOUT_S",
    "SomaMeter",
    "recommend_mode",
]

#!/usr/bin/env python3
"""
Frontier Trajectory Logger & CoT-Proxy Exporter (soma.frontier_trajectory/0.1).

Captures verified multi-turn engineering/research trajectories from frontier
models (Gemini, Astra / GPT-5.6 Luna, etc.) during real Soma work, and exports
CoT-Proxy SFT datasets (arXiv:2611.33148) for Qwen3-4B-Thinking-2507 or Soma
Offline Giant-Organ Detach.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "soma.frontier_trajectory/0.1"
DEFAULT_DIR = Path(__file__).resolve().parent
DEFAULT_EPISODES_PATH = DEFAULT_DIR / "episodes.jsonl"
DEFAULT_NOTES_DIR = DEFAULT_DIR / "notes"

REQUIRED_TOP_KEYS = {"schema", "id", "timestamp", "teacher", "domain", "task", "turns", "verifier"}
VALID_COT_ACCESS = {"summary", "none", "full"}


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len] or "episode"


def make_episode(
    *,
    provider: str,
    model: str,
    domain: str,
    task: str,
    turns: list[dict[str, Any]],
    gate: str,
    passed: bool,
    repaired: bool = False,
    cot_access: str = "summary",
    reasoning_effort: str = "high",
    system_context: str = "",
    verifier_notes: str = "",
    tags: list[str] | None = None,
    episode_id: str | None = None,
) -> dict[str, Any]:
    """Construct a validated soma.frontier_trajectory/0.1 episode dict."""
    now = datetime.now(timezone.utc)
    ts = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    eid = episode_id or f"{now.strftime('%Y-%m-%dT%H-%M-%SZ')}_{_slugify(domain)}_{_slugify(task, 24)}"
    ep: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "id": eid,
        "timestamp": ts,
        "teacher": {
            "provider": provider,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "cot_access": cot_access,
        },
        "domain": domain,
        "task": task,
        "system_context": system_context,
        "turns": turns,
        "verifier": {
            "gate": gate,
            "passed": bool(passed),
            "repaired": bool(repaired),
            "notes": verifier_notes,
        },
        "tags": tags or [],
    }
    validate_episode(ep)
    return ep


def validate_episode(ep: dict[str, Any]) -> None:
    """Raise ValueError if an episode dict violates soma.frontier_trajectory/0.1."""
    missing = REQUIRED_TOP_KEYS - set(ep.keys())
    if missing:
        raise ValueError(f"Missing required keys: {sorted(missing)}")
    if ep["schema"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema {ep['schema']!r}, expected {SCHEMA_VERSION!r}")

    teacher = ep["teacher"]
    for key in ("provider", "model", "cot_access"):
        if not isinstance(teacher.get(key), str) or not teacher[key]:
            raise ValueError(f"teacher.{key} must be a non-empty string")
    if teacher["cot_access"] not in VALID_COT_ACCESS:
        raise ValueError(f"teacher.cot_access must be one of {sorted(VALID_COT_ACCESS)}")

    turns = ep["turns"]
    if not isinstance(turns, list) or not turns:
        raise ValueError("turns must be a non-empty list")
    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict) or not turn.get("action"):
            raise ValueError(f"turns[{idx}].action must be a non-empty string")

    verifier = ep["verifier"]
    if not isinstance(verifier.get("gate"), str) or not verifier["gate"]:
        raise ValueError("verifier.gate must be a non-empty string")
    if not isinstance(verifier.get("passed"), bool):
        raise ValueError("verifier.passed must be a boolean")


def render_markdown_note(ep: dict[str, Any]) -> str:
    """Render a human-readable markdown note for docs/trajectories/notes/."""
    t = ep["teacher"]
    v = ep["verifier"]
    status = "PASS" if v["passed"] else "FAIL"
    lines = [
        f"# {ep['id']}",
        "",
        f"- **Timestamp:** `{ep['timestamp']}`",
        f"- **Teacher:** `{t['provider']}/{t['model']}` (`cot_access={t['cot_access']}`, `effort={t.get('reasoning_effort', 'n/a')}`)",
        f"- **Domain:** `{ep['domain']}`",
        f"- **Verifier:** `{status}` via `{v['gate']}` (repaired={v.get('repaired', False)})",
        "",
        "## Task",
        ep["task"],
        "",
    ]
    if ep.get("system_context"):
        lines.extend(["## Context", ep["system_context"], ""])
    lines.append("## Trajectory")
    for idx, turn in enumerate(ep["turns"], start=1):
        lines.append(f"### Turn {idx}")
        if turn.get("reasoning_summary"):
            lines.append(f"**Reasoning Summary (CoT-Proxy):** {turn['reasoning_summary']}")
        lines.append(f"**Action:**\n```\n{turn['action']}\n```")
        if turn.get("observation"):
            lines.append(f"**Observation:**\n```\n{turn['observation']}\n```")
        lines.append("")
    if v.get("notes"):
        lines.extend(["## Verifier Notes", v["notes"], ""])
    return "\n".join(lines)


def append_episode(
    ep: dict[str, Any],
    jsonl_path: Path = DEFAULT_EPISODES_PATH,
    write_note: bool = False,
    notes_dir: Path = DEFAULT_NOTES_DIR,
) -> Path | None:
    """Validate and append an episode to episodes.jsonl (and optional markdown note)."""
    validate_episode(ep)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    if write_note:
        notes_dir.mkdir(parents=True, exist_ok=True)
        note_path = notes_dir / f"{ep['id']}.md"
        note_path.write_text(render_markdown_note(ep), encoding="utf-8")
        return note_path
    return None


def load_episodes(jsonl_path: Path = DEFAULT_EPISODES_PATH) -> list[dict[str, Any]]:
    """Load and validate all episodes from a JSONL file."""
    if not jsonl_path.exists():
        return []
    episodes: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            ep = json.loads(raw)
            try:
                validate_episode(ep)
            except ValueError as exc:
                raise ValueError(f"{jsonl_path}:{line_no}: {exc}") from exc
            episodes.append(ep)
    return episodes


def format_cot_proxy_messages(ep: dict[str, Any], mode: str = "proxy") -> list[dict[str, str]]:
    """
    Convert a trajectory into chat messages for CoT-Proxy SFT (arXiv:2611.33148).

    mode='proxy': '<think></think>\\n[Reasoning Summary]: ...\\n{action}'
    mode='action-only': '<think></think>\\n{action}'
    """
    if mode not in {"proxy", "action-only"}:
        raise ValueError(f"Unsupported mode {mode!r}; use 'proxy' or 'action-only'")

    messages: list[dict[str, str]] = []
    if ep.get("system_context"):
        messages.append({"role": "system", "content": ep["system_context"]})
    messages.append({"role": "user", "content": ep["task"]})

    for turn in ep["turns"]:
        summary = (turn.get("reasoning_summary") or "").strip()
        action = turn["action"].strip()
        if mode == "proxy" and summary:
            content = f"<think></think>\n[Reasoning Summary]: {summary}\n{action}"
        else:
            content = f"<think></think>\n{action}"
        messages.append({"role": "assistant", "content": content})

        obs = (turn.get("observation") or "").strip()
        if obs:
            messages.append({"role": "tool", "content": obs})

    return messages


def export_cot_proxy(
    jsonl_path: Path,
    out_path: Path,
    *,
    mode: str = "proxy",
    include_failed: bool = False,
) -> int:
    """Export verified episodes to CoT-Proxy SFT JSONL. Returns exported count."""
    episodes = load_episodes(jsonl_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            if not include_failed and not ep["verifier"]["passed"]:
                continue
            record = {
                "id": ep["id"],
                "domain": ep["domain"],
                "teacher_model": ep["teacher"]["model"],
                "repaired": ep["verifier"].get("repaired", False),
                "messages": format_cot_proxy_messages(ep, mode=mode),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def compute_stats(jsonl_path: Path) -> dict[str, Any]:
    """Compute summary counts over logged episodes."""
    episodes = load_episodes(jsonl_path)
    passed = sum(1 for ep in episodes if ep["verifier"]["passed"])
    repaired = sum(1 for ep in episodes if ep["verifier"].get("repaired"))
    by_model = Counter(f"{ep['teacher']['provider']}/{ep['teacher']['model']}" for ep in episodes)
    by_domain = Counter(ep["domain"] for ep in episodes)
    return {
        "total": len(episodes),
        "passed": passed,
        "failed": len(episodes) - passed,
        "repaired": repaired,
        "by_model": dict(by_model),
        "by_domain": dict(by_domain),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Soma Frontier Trajectory Logger & CoT-Proxy Exporter")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", help="Append an episode from a JSON file")
    p_add.add_argument("episode_json", type=Path, help="Path to JSON file matching soma.frontier_trajectory/0.1")
    p_add.add_argument("--db", type=Path, default=DEFAULT_EPISODES_PATH, help="Target episodes.jsonl path")
    p_add.add_argument("--note", action="store_true", help="Also write a readable markdown note in notes/")
    p_add.add_argument("--notes-dir", type=Path, default=None,
                       help="Optional markdown notes directory (defaults to <db parent>/notes)")

    p_exp = sub.add_parser("export", help="Export verified episodes to CoT-Proxy SFT JSONL")
    p_exp.add_argument("--db", type=Path, default=DEFAULT_EPISODES_PATH, help="Source episodes.jsonl path")
    p_exp.add_argument("--out", type=Path, required=True, help="Output SFT JSONL path")
    p_exp.add_argument("--mode", choices=["proxy", "action-only"], default="proxy")
    p_exp.add_argument("--include-failed", action="store_true", help="Include failed episodes too")

    p_stats = sub.add_parser("stats", help="Print dataset statistics")
    p_stats.add_argument("--db", type=Path, default=DEFAULT_EPISODES_PATH)

    p_val = sub.add_parser("validate", help="Validate all lines in episodes.jsonl")
    p_val.add_argument("--db", type=Path, default=DEFAULT_EPISODES_PATH)

    args = parser.parse_args(argv)

    if args.cmd == "add":
        ep = json.loads(args.episode_json.read_text(encoding="utf-8"))
        notes_dir = args.notes_dir if args.notes_dir is not None else args.db.parent / "notes"
        note_path = append_episode(ep, jsonl_path=args.db, write_note=args.note, notes_dir=notes_dir)
        print(f"Appended {ep['id']} -> {args.db}" + (f" (note: {note_path})" if note_path else ""))
        return 0

    if args.cmd == "export":
        n = export_cot_proxy(args.db, args.out, mode=args.mode, include_failed=args.include_failed)
        print(f"Exported {n} episode(s) -> {args.out} (mode={args.mode})")
        return 0

    if args.cmd == "stats":
        print(json.dumps(compute_stats(args.db), indent=2))
        return 0

    if args.cmd == "validate":
        eps = load_episodes(args.db)
        print(f"OK: {len(eps)} valid episode(s) in {args.db}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
